# scheduler_with_dag.py
import asyncio
import time
import traceback
import logging
import json
import difflib
import re
import copy
import os
from argparse import OPTIONAL
from dataclasses import asdict
from typing import Any, Dict, Optional, Callable, List, Tuple, Union, Set

from sympy import N
from aag.config.engine_config import *

from aag.models.graph_workflow_dag import GraphWorkflowDAG, WorkflowStep, OutputSchema, OutputField, dag_info_to_frontend_format
from aag.models.task_types import GraphAnalysisSubType, GraphAnalysisType
from aag.reasoner.model_deployment import Reasoner
from aag.reasoner.async_call import call_blocking_async, call_reasoner_async
from aag.engine.router import QueryRouter, QueryType, RouteDecision
from aag.computing_engine.computing_engine import ComputingEngine
from aag.expert_search_engine.search import ExpertSearchEngine
from aag.data_pipeline.data_transformer.dataset_manager import DatasetManager
from aag.config.data_upload_config import DatasetConfig
from aag.engine.dependency_resolver import DataDependencyResolver
from aag.expert_search_engine.database.datatype import VertexData, EdgeData, GraphData
from aag.utils.graph_conversion import flatten_graph, reconstruct_graph
from aag.utils.data_utils import take_sample
from aag.utils.stage_tracing import log_stage_event, set_trace_fields, stage_timer
from aag.rag_engine.vector_rag import VectorRAG
from aag.rag_engine.graph_rag import GraphRAG
from aag.reasoner.prompt_template.llm_prompt_en import rag_prompt
from aag.error_recovery.error_manager import ErrorRecovery

logger = logging.getLogger(__name__)

class Scheduler:
    """
    Unified scheduler: retrieval / graph computation / graph learning / LLM.
    Holds the DAG and runs steps according to dependencies.
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self.reasoner: Optional[Reasoner] = None
        self.computing_engine: Optional[ComputingEngine] = None
        self.expert_search_engine: Optional[ExpertSearchEngine] = None
        self.dag: Optional[GraphWorkflowDAG] = None
        self.rag_engine: Optional[VectorRAG] = None
        self.graph_rag_engine: Optional[GraphRAG] = None
        
        self.dataset_manager: Optional[DatasetManager] = None
        self.data_dependency_resolver: Optional[DataDependencyResolver] = None
        self.error_recovery: Optional[ErrorRecovery] = None

        self.current_dataset_name: Optional[str] = None  # Dataset-level name (for text datasets, this is the dataset name)
        self.current_dataset: Optional[List[DatasetConfig]] = None  # Original dataset config (text/graph, never changes)
        self.current_graph_dataset: Optional[DatasetConfig] = None  # Current graph dataset config (may be converted graph)
        self.global_graph: Optional[GraphData] = None
        self.query_id_mapping: Dict[str, int] = {}
        self._step_ready_ns: Dict[int, int] = {}
        # Maximum number of dependency-ready DAG steps executed concurrently
        # inside one request.  Keep the production-compatible default at one;
        # benchmarks and callers can opt into ready-set parallelism explicitly.
        self.dag_max_concurrency = 1

        self._initialize_components()

        self.on_step_start: Optional[Callable[["WorkflowStep"], None]] = None
        self.on_step_end: Optional[Callable[["WorkflowStep"], None]] = None

    def configure_dag_concurrency(self, value: int) -> None:
        """Set request-local DAG parallelism.

        This controls independent workflow steps, not OpenMP threads inside one
        native operator.  Request schedulers are shallow copies, so changing it
        on a normal request never mutates another request's execution policy.
        """
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("dag concurrency must be a positive integer")
        self.dag_max_concurrency = value



    def _initialize_components(self):
        """Initialize scheduler components."""
        print("Initializing Scheduler components...")

        self._init_reasoner()

        self._init_computing_engine()

        self._init_expert_search_engine()

        self._init_dataset_manager()
        
        self._init_router()

        self._init_rag_engine()

        self._init_graph_rag_engine()

        self._init_error_recovery()

        self._init_data_dependency_resolver()

    def fork_request_context(self) -> "Scheduler":
        """Create request-local workflow state while sharing heavy services.

        The reasoner, dataset, expert index, and computing engine are expensive
        read-mostly/shared services. DAG execution state is request-specific and
        must not be stored on the singleton scheduler during concurrent calls.
        """
        request_scheduler = copy.copy(self)
        request_scheduler.dag = None
        request_scheduler.query_id_mapping = {}
        request_scheduler._step_ready_ns = {}
        request_scheduler.on_step_start = None
        request_scheduler.on_step_end = None
        request_scheduler.error_recovery = ErrorRecovery()
        request_scheduler.data_dependency_resolver = DataDependencyResolver(
            request_scheduler.reasoner,
            request_scheduler.error_recovery,
        )
        if self.data_dependency_resolver is not None:
            graph_nodes = self.data_dependency_resolver.global_vertices
            graph_edges = self.data_dependency_resolver.global_edges
            if graph_nodes is not None and graph_edges is not None:
                request_scheduler.data_dependency_resolver.set_global_graph(
                    graph_nodes,
                    graph_edges,
                )
        return request_scheduler
    
    def _init_reasoner(self):
        """Initialize reasoner."""
        try:
            self.reasoner = Reasoner(self.config.reasoner)
            print("✓ Reasoner initialized")
        except Exception as e:
            print(f"✗ Reasoner initialization failed: {e}")
            raise
    
    def _init_computing_engine(self):
        """Initialize computing engine."""
        try:
            self.computing_engine = ComputingEngine()
            # Device scheduling is part of graph execution even when Neo4j is
            # disabled. Share the already configured Reasoner so the online
            # scheduler does not create a second model client or instance.
            self.computing_engine.reasoner = self.reasoner
            neo4j_config_dict = self.config.retrieval.database.neo4j
            if neo4j_config_dict.get("enabled", False):
                self.computing_engine.initialize_graph_query_engine(
                    neo4j_config=neo4j_config_dict,
                    reasoner=self.reasoner
                )
                print("✓ ComputingEngine with GraphQueryEngine initialized")
            else:
                print("✓ ComputingEngine initialized (GraphQueryEngine disabled)")
        except Exception as e:
            print(f"✗ ComputingEngine initialization failed: {e}")
            raise
    
    def _init_expert_search_engine(self):
        """Initialize expert search engine."""
        try:
            self.expert_search_engine = ExpertSearchEngine(self.config.retrieval)
            print("✓ ExpertSearchEngine initialized")
        except Exception as e:
            print(f"✗ ExpertSearchEngine initialization failed: {e}")
            raise
    
    def _init_dataset_manager(self):
        """Initialize dataset manager."""
        try:
            self.dataset_manager = DatasetManager()
            print("✓ DatasetManager initialized")
        except Exception as e:
            print(f"✗ DatasetManager initialization failed: {e}")
            raise
    
    def _init_data_dependency_resolver(self):
        """Initialize data dependency resolver."""
        try:
            # Note: error_recovery will be set after initialization
            self.data_dependency_resolver = DataDependencyResolver(self.reasoner, self.error_recovery)
            print("✓ DataDependencyResolver initialized")
        except Exception as e:
            print(f"✗ DataDependencyResolver initialization failed: {e}")
            raise

    def _init_router(self):
        try:
            self.router = QueryRouter(reasoner=self.reasoner)
            print("✓ Reasoner initialized")
        except Exception as e:
            print(f"✗ Reasoner initialization failed: {e}")
            raise

    def _init_rag_engine(self):
        try:
            self.rag_engine = VectorRAG(self.config.retrieval)
            print(f"✓ RAGEngine initialized")
        except Exception as e:
            print(f"✗ RAGEngineinitialization failed: {e}")
            raise

    def _init_graph_rag_engine(self):
        neo4j_config_dict = self.config.retrieval.database.neo4j
        if not neo4j_config_dict.get("enabled", False):
            self.graph_rag_engine = None
            print("✓ GraphRAG disabled (Neo4j disabled)")
            return

        try:
            self.graph_rag_engine = GraphRAG(
                self.config.retrieval,
                llm_env_=self.reasoner,
                pruning=30,
                data_type="qa",
                pruning_mode="embedding_for_perentity",
            )
            print("✓ GraphRAG initialized")
        except Exception as e:
            print(f"✗ GraphRAG initialization failed: {e}")
            raise

    def _init_error_recovery(self):
        """Initialize error recovery module."""
        try:
            self.error_recovery = ErrorRecovery()
            print("✓ ErrorRecoveryModule initialized")
        except Exception as e:
            print(f"✗ ErrorRecoveryModule initialization failed: {e}")
            raise

    def list_datasets(self, dtype: Optional[str] = None) -> Dict[str, List[str]]:
        return self.dataset_manager.list_datasets(dtype)

    def specific_analysis_dataset(self, name: str, dtype: Optional[str] = None) -> Optional[List[DatasetConfig]]:
        """
        Set the original dataset for analysis
        
        Args:
            name: Dataset name (dataset-level)
            dtype: Dataset type (optional)
            
        Returns:
            List[DatasetConfig] - list of configs (single for graph/table, multiple for text)
            None if not found
        """
        self.current_dataset = self.dataset_manager.get_dataset_info(name, dtype)
        
        # Store dataset-level name
        self.current_dataset_name = name
        if self.current_dataset is None or len(self.current_dataset) == 0:
            self.current_dataset = None
            self.current_graph_dataset = None
            self.global_graph = None
            return None
        
        # Handle graph datasets
        if self.dataset_manager.get_dataset_original_type(self.current_dataset_name) == "graph":
            self.current_graph_dataset = self.current_dataset[0]
            global_vertices, global_edges = self.dataset_manager.get_dataset_content(self.current_graph_dataset)
            self.global_graph = GraphData(vertices=global_vertices, edges=global_edges)
            graph_nodes, graph_edges = flatten_graph(global_vertices, global_edges)
            self.data_dependency_resolver.set_global_graph(graph_nodes, graph_edges)
            
            neo4j_config_dict = self.config.retrieval.database.neo4j
            if neo4j_config_dict.get("enabled", False):
                self.dataset_manager.load_graph_to_neo4j(
                    self.current_graph_dataset,
                    self.current_dataset_name,
                    neo4j_config_dict
                )
        else:
            # Text/table dataset
            self.current_graph_dataset = None
            self.global_graph = None
        
        return self.current_dataset

    def _normalize_graph_mode(self, mode: str) -> str:
        """
        Normalize graph execution mode.
        Supported modes: normal | interact | expert
        """
        normalized = (mode or "normal").strip().lower()
        allowed_modes = {"normal", "interact", "expert"}
        if normalized not in allowed_modes:
            raise ValueError(
                f"Unsupported mode '{mode}'; use normal / interact / expert"
            )
        return normalized

    async def execute(
        self, 
        query: str, 
        decompose: bool = True, 
        mode: str = "normal",
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> Union[str, Dict[str, Any]]:
        """
        Execute query with dataset type validation.

        Args:
            query: User query.
            decompose: Whether to decompose the query.
            mode: "normal" | "interact" | "expert".
            callback: Optional callback for streaming (e.g. DAG); signature callback(data: Dict).

        Returns:
            Normal: analysis result string.
            Interact/expert: dict with dag_info, message, etc.

        Validates:
            1. RAG query + graph dataset → Error (graph data cannot do retrieval)
            2. GRAPH query + text dataset → Check if converted graph exists
        """
        try:
            mode = self._normalize_graph_mode(mode)
        except ValueError as mode_err:
            return f"❌ Error: {mode_err}"

        explicit_route = self._explicit_algorithm_route_decision(query)

        # A continuing-session turn that only compares or summarizes results
        # already present in CONVERSATION_HISTORY is an LLM reasoning task, not
        # a database graph query. Small local models occasionally route phrases
        # such as "the first and second accounts" to GRAPH_QUERY, which fails
        # when Neo4j is intentionally disabled and violates result-reuse
        # semantics.
        if explicit_route is None and self._is_history_only_reasoning_query(query):
            logger.info(
                "♻️ Reusing conversation results through the shared LLM; "
                "router and graph tools are not needed for this turn"
            )
            return await call_reasoner_async(
                self.reasoner,
                self.reasoner.general_query_response,
                query,
                operation_name="history_result_reasoning",
            )

        if explicit_route is not None:
            decision = explicit_route
        else:
            decision = await self.router.route_async(query=query)
        logger.info(f"🚦[Router] query_type={decision.query_type}, reason={decision.reason}")

        if not self.current_dataset or not self.current_dataset_name:
            return "⚠️ No dataset selected; please set the analysis target first."
        
        original_type = self.dataset_manager.get_dataset_original_type(self.current_dataset_name)

        if decision.query_type == QueryType.RAG:
            if original_type == "graph":
                return await self._execute_graph_rag(query)
            else:
                return await self._execute_rag(query)

        elif decision.query_type == QueryType.GRAPH_QUERY:
            if original_type != "graph":
                converted_graph_config = self.dataset_manager.get_converted_graph_dataset(self.current_dataset_name)
                if not converted_graph_config:
                    return "❌ Error: Graph query requires graph data; current dataset is not graph and has no converted graph."
                self.current_graph_dataset = converted_graph_config
            
            return await self._execute_graph_query(query)
        
        elif decision.query_type == QueryType.GRAPH:
            if original_type == "text":
                converted_graph_config = self.dataset_manager.get_converted_graph_dataset(self.current_dataset_name)
                if not converted_graph_config:
                    return "❌ Error: Current dataset is text and has not been converted to graph. Please run text-to-graph conversion first."
                
                self.current_graph_dataset = converted_graph_config
                global_vertices, global_edges = self.dataset_manager.get_dataset_content(self.current_graph_dataset)
                self.global_graph = GraphData(vertices=global_vertices, edges=global_edges)
                graph_nodes, graph_edges = flatten_graph(global_vertices, global_edges)
                self.data_dependency_resolver.set_global_graph(graph_nodes, graph_edges)         
            
            return await self._execute_graph(query, decompose=decompose, mode=mode, callback=callback)
        
        return await call_reasoner_async(
            self.reasoner,
            self.reasoner.general_query_response,
            query,
            operation_name="general_query_response",
        )

    def _is_history_only_reasoning_query(self, query: str) -> bool:
        """Recognize a read-only follow-up in a delimited real conversation.

        The current turn remains natural language and is answered by the LLM.
        This only prevents the router from turning prior result references into
        a Neo4j or graph-algorithm request. Any algorithm explicitly named in
        CURRENT_USER_REQUEST keeps the normal graph path.
        """
        if not re.search(
            r"<CONVERSATION_HISTORY>.*?</CONVERSATION_HISTORY>",
            query or "",
            flags=re.IGNORECASE | re.DOTALL,
        ):
            return False
        if not re.search(
            r"<CURRENT_USER_REQUEST>.*?</CURRENT_USER_REQUEST>",
            query or "",
            flags=re.IGNORECASE | re.DOTALL,
        ):
            return False
        return not self._explicit_algorithms_from_query(query)

    def _explicit_algorithm_route_decision(
        self, query: str
    ) -> Optional[RouteDecision]:
        """Keep explicit supported algorithms on the graph workflow path.

        The route is a hard validation constraint only. Query rewriting, DAG
        planning, operator parameter validation, execution, and reporting keep
        their existing LLM/workflow path.
        """
        algorithms = self._explicit_algorithms_from_query(query)
        if not algorithms:
            return None
        return RouteDecision(
            query_type=QueryType.GRAPH,
            reason=(
                "CURRENT_USER_REQUEST explicitly names supported graph "
                f"algorithm(s): {', '.join(algorithms)}"
            ),
        )
    

    async def _execute_graph(
        self, 
        query: str, 
        decompose: bool = True, 
        mode: str = "normal",
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> Union[str, Dict[str, Any]]:
        """
        Execute graph analysis query.

        Args:
            query: User query.
            decompose: Whether to decompose the query.
            mode: "normal" | "interact" | "expert".
            callback: Optional callback for streaming (e.g. DAG); signature callback(data: Dict).

        Returns:
            Normal: analysis result string.
            Interact/expert: DAG info dict.

        Uses self.current_graph_dataset (which may be converted graph for text datasets).
        """
        if not self.computing_engine._initialized:
            await self.computing_engine.initialize()

        if not self.current_graph_dataset:
            return "⚠️ No graph dataset selected; please set the analysis target first."
        
        if not self.global_graph:
            return "⚠️ Graph data not loaded; please load graph data first."

        mode = self._normalize_graph_mode(mode)

        if mode == "expert":
            return await call_reasoner_async(
                self.reasoner,
                self._execute_graph_expert_mode,
                query,
                operation_name="build_expert_dag",
            )

        with stage_timer(logger, "workflow.plan_dag"):
            await call_reasoner_async(
                self.reasoner,
                self._build_dag_from_query,
                query,
                decompose,
                callback,
                operation_name="build_dag_from_query",
            )
        with stage_timer(logger, "workflow.select_algorithms"):
            await self._select_algorithms_async(callback=callback)

        print("✅ Initial DAG build and algorithm selection done")
        self.dag.print_dag_info()

        # 规划完成后立即下发 DAG（拆解/选算法过程已通过 callback 逐条流式下发），
        if callback:
            callback({
                "type": "result",
                "contentType": "dag",
                "content": dag_info_to_frontend_format(self.dag.get_dag_info()),
            })

        if mode == "interact":
            dag_info = self.dag.get_dag_info()
            return {
                "message": "DAG generated; please choose next action.",
                "dag_info": dag_info
            }
        
        with stage_timer(logger, "workflow.resolve_data_dependencies"):
            await self._resolve_data_dependencies_async()
        self.dag.print_data_dependency()
        print("✅ DAG build and algorithm selection done; starting computation")

        # Route node execution events (on_step_start/on_step_end) through the
        # streaming callback. None clears stale hooks from a previous request.
        self.on_step_start = self.on_step_end = callback

        with stage_timer(logger, "workflow.execute_dag"):
            analysis_result = await self._run_algorithm_pipeline2()
        
        if callback and mode == "normal":
            dag_info = self.dag.get_dag_info()
            return {
                "analysis_result": analysis_result,
                "dag_info": dag_info
            }
        return analysis_result

    @staticmethod
    def _normalize_algorithm_token(raw_name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", (raw_name or "").strip().lower())

    @staticmethod
    def _validate_post_processing_code(
        code: str,
        algorithm_name: Optional[str] = None,
    ) -> None:
        """Reject generated post-processing that recomputes graph algorithms.

        ``process(data)`` receives the completed algorithm output, not a
        NetworkX graph.  Re-entering NetworkX here both corrupts semantics and
        duplicates the resource usage measured by workload benchmarks.
        """
        if not code:
            return

        forbidden_patterns = {
            r"\bnx\s*\.": "NetworkX alias 'nx'",
            r"\bnetworkx\b": "the NetworkX module",
            r"\bG\b": "an undefined graph variable 'G'",
        }
        if algorithm_name:
            forbidden_patterns[
                rf"\b{re.escape(algorithm_name)}\s*\("
            ] = f"a second call to '{algorithm_name}'"

        for pattern, description in forbidden_patterns.items():
            if re.search(pattern, code, flags=re.IGNORECASE):
                raise ValueError(
                    "Post-processing must transform the existing algorithm "
                    f"output in data; it may not use {description}."
                )

    @staticmethod
    def _current_user_request_scope(query: str) -> str:
        """Return the current turn without treating transcript text as intent."""
        match = re.search(
            r"<CURRENT_USER_REQUEST>\s*(.*?)\s*</CURRENT_USER_REQUEST>",
            query or "",
            flags=re.IGNORECASE | re.DOTALL,
        )
        return match.group(1).strip() if match else (query or "")

    def _explicit_algorithms_from_query(self, query: str) -> List[str]:
        """Return algorithms explicitly requested by the current user turn."""
        scoped_query = self._current_user_request_scope(query)
        normalized_query = self._normalize_algorithm_token(scoped_query)
        if not scoped_query.strip() or not self.expert_search_engine:
            return []
        no_recompute_pattern = (
            r"不要(?:重新)?(?:计算|运行|执行)|do\s+not\s+(?:re)?run"
        )
        if re.search(no_recompute_pattern, scoped_query, flags=re.IGNORECASE):
            # A multi-step request may positively request algorithms in early
            # branches and say "do not rerun" only for the final aggregation.
            # Treat it as result reuse only when no affirmative execution verb
            # remains after removing the negative instruction.
            positive_scope = re.sub(
                no_recompute_pattern,
                "",
                scoped_query,
                flags=re.IGNORECASE,
            )
            if not re.search(
                r"\b(run|compute|calculate|execute|train|apply)\b|(?:计算|运行|执行)",
                positive_scope,
                flags=re.IGNORECASE,
            ):
                return []

        matches = []
        # These are exact algorithm-name translations, not semantic guesses.
        # Keeping them here makes Chinese and English frozen workloads obey the
        # same hard-constraint path while route and DAG planning remain LLM based.
        explicit_aliases = {
            "介数中心性": "betweenness_centrality",
            "中介中心性": "betweenness_centrality",
        }
        for alias, algorithm_id in explicit_aliases.items():
            if (
                alias in scoped_query
                and algorithm_id in self.expert_search_engine.algo_index
            ):
                matches.append(
                    (len(self._normalize_algorithm_token(algorithm_id)), algorithm_id)
                )
        for algorithm_id in self.expert_search_engine.algo_index.keys():
            if not isinstance(algorithm_id, str):
                continue
            normalized_id = self._normalize_algorithm_token(algorithm_id)
            if normalized_id and normalized_id in normalized_query:
                matches.append((len(normalized_id), algorithm_id))

        # Prefer the longest identifier first and remove duplicates while
        # preserving order. A query-wide hard constraint is safe only when
        # this list contains exactly one algorithm.
        matches.sort(key=lambda item: item[0], reverse=True)
        return list(dict.fromkeys(algorithm_id for _, algorithm_id in matches))

    def _explicit_algorithm_from_query(self, query: str) -> Optional[str]:
        """Return the one explicitly named algorithm, or ``None`` for many.

        LLM planning is intentionally kept in the workflow, but an explicit
        algorithm name is a hard user constraint rather than a suggestion that
        the rewrite/classification stages may silently discard.
        """
        matches = self._explicit_algorithms_from_query(query)
        return matches[0] if len(matches) == 1 else None

    def _algorithm_from_mapped_concepts(
        self,
        mapped_concepts: Any,
    ) -> Optional[str]:
        """Return one validated algorithm produced by LLM query rewriting.

        A complex query may legitimately map to multiple algorithms. In that
        case the DAG planner remains responsible for assigning them to steps;
        only a unique mapping is promoted to a query-wide constraint.
        """
        if not isinstance(mapped_concepts, list):
            return None

        validated_algorithms = set()
        for mapping in mapped_concepts:
            if not isinstance(mapping, dict):
                continue
            mapped_to = mapping.get("mapped_to")
            if not isinstance(mapped_to, str) or not mapped_to.strip():
                continue
            resolved_algorithm = self._resolve_expert_algorithm(mapped_to)
            if resolved_algorithm:
                validated_algorithms.add(resolved_algorithm)

        if len(validated_algorithms) == 1:
            return next(iter(validated_algorithms))
        if len(validated_algorithms) > 1:
            logger.info(
                "ℹ️ LLM rewrite mapped multiple algorithms; leaving assignment "
                "to the DAG planner: %s",
                sorted(validated_algorithms),
            )
        return None

    @staticmethod
    def _is_dependency_aggregation_step(step: WorkflowStep, parent_ids: List[int]) -> bool:
        """Recognize a downstream result merge that must not rerun an algorithm."""
        if not parent_ids:
            return False
        question = step.question.lower()
        aggregation_terms = (
            "report",
            "summarize",
            "combine",
            "merge",
            "intersection",
            "compare",
        )
        execution_terms = ("run ", "execute ", "train ", "apply ", "compute ")
        return (
            (
                any(term in question for term in aggregation_terms)
                or len(parent_ids) >= 2
            )
            and not any(term in question for term in execution_terms)
        )

    @staticmethod
    def _deterministic_dependency_aggregation(
        question: str,
        execution_data: Dict[str, Any],
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Execute a validated Top-K/ID intersection without generated code."""
        question_lower = question.lower()
        ranking_aggregation_terms = (
            "intersection",
            "compare",
            "common account",
            "shared account",
            "交集",
            "比较",
            "共同账户",
            "同时上榜",
            "两份名单",
            "两份榜单",
        )
        if not any(term in question_lower for term in ranking_aggregation_terms):
            return None

        # Prefer namespaced values because the compatibility aliases below use
        # first-writer-wins semantics and both branches expose
        # ``original_result``.  The step prefix also lets us select the GNN
        # metrics from the same branch as ``suspicious_node_ids``.
        ranking_key = next(
            (
                key
                for key, value in execution_data.items()
                if re.fullmatch(r"step_[^_]+_top_10_nodes", key)
                and isinstance(value, dict)
            ),
            None,
        )
        # The DAG planner may shorten a ranking step to only the algorithm
        # invocation and drop the trailing "retain the top ten" instruction.
        # In that case the parent exposes the complete score mapping as
        # ``step_<id>_original_result`` instead of ``top_10_nodes``.  Recover
        # the requested Top-10 only from a pure numeric mapping so a GNN result
        # dictionary (metrics, lists, strings, ...) cannot be mistaken for a
        # ranking output.
        if ranking_key is None:
            raw_ranking_key = next(
                (
                    key
                    for key, value in execution_data.items()
                    if re.fullmatch(r"step_[^_]+_original_result", key)
                    and isinstance(value, dict)
                    and bool(value)
                    and all(
                        isinstance(score, (int, float))
                        and not isinstance(score, bool)
                        for score in value.values()
                    )
                ),
                None,
            )
            if raw_ranking_key is not None:
                raw_scores = execution_data[raw_ranking_key]
                top_10_nodes = dict(
                    sorted(
                        raw_scores.items(),
                        key=lambda item: (-float(item[1]), str(item[0])),
                    )[:10]
                )
            else:
                top_10_nodes = execution_data.get("top_10_nodes")
        else:
            top_10_nodes = execution_data.get(ranking_key)
        suspicious_key = next(
            (
                key
                for key, value in execution_data.items()
                if re.fullmatch(r"step_[^_]+_suspicious_node_ids", key)
                and isinstance(value, (list, tuple, set))
            ),
            None,
        )
        suspicious_node_ids = (
            execution_data.get(suspicious_key)
            if suspicious_key
            else execution_data.get("suspicious_node_ids")
        )
        if not isinstance(top_10_nodes, dict) or not isinstance(
            suspicious_node_ids, (list, tuple, set)
        ):
            # CPU-only DAGs commonly merge two ranking branches. All parent
            # fields are namespaced by step below so identically named
            # ``top_10_nodes`` outputs cannot overwrite one another.
            ranking_results = {
                key: value
                for key, value in execution_data.items()
                if re.fullmatch(r"step_[^_]+_top_10_nodes", key)
                and isinstance(value, dict)
            }
            # A planner can preserve the two ranking algorithms while dropping
            # one branch's "retain the top ten" clause.  Recover that branch
            # from its namespaced raw score mapping, just as the ranking+GNN
            # path above does.  Existing explicit Top-10 output wins, and only
            # pure numeric mappings qualify so GNN metric dictionaries cannot
            # be mistaken for rankings.
            for key, scores in execution_data.items():
                raw_match = re.fullmatch(r"(step_[^_]+)_original_result", key)
                if (
                    raw_match is None
                    or not isinstance(scores, dict)
                    or not scores
                    or not all(
                        isinstance(score, (int, float))
                        and not isinstance(score, bool)
                        for score in scores.values()
                    )
                ):
                    continue
                canonical_key = f"{raw_match.group(1)}_top_10_nodes"
                ranking_results.setdefault(
                    canonical_key,
                    dict(
                        sorted(
                            scores.items(),
                            key=lambda item: (-float(item[1]), str(item[0])),
                        )[:10]
                    ),
                )
            if len(ranking_results) < 2:
                return None

            ordered_rankings = list(ranking_results.items())
            shared_ids = set(map(str, ordered_rankings[0][1]))
            for _, ranking in ordered_rankings[1:]:
                shared_ids.intersection_update(map(str, ranking))
            intersection = [
                str(node_id)
                for node_id in ordered_rankings[0][1]
                if str(node_id) in shared_ids
            ]
            result = {
                "top_10_results": ranking_results,
                "intersection": intersection,
                "intersection_count": len(intersection),
            }
            output_schema = {
                "description": "Combined CPU ranking workflow results",
                "type": "dict",
                "fields": {
                    "top_10_results": {
                        "type": "dict",
                        "field_description": "Top-ten ranking from each DAG branch",
                    },
                    "intersection": {
                        "type": "list",
                        "field_description": "Node IDs shared by all top-ten rankings",
                    },
                    "intersection_count": {
                        "type": "int",
                        "field_description": "Number of shared node IDs",
                    },
                },
            }
            return output_schema, {
                "algorithm": "deterministic_dependency_aggregation",
                "success": True,
                "result": result,
                "error": None,
                "summary": (
                    "Combined existing CPU ranking outputs without rerunning "
                    "graph algorithms."
                ),
            }

        suspicious_ids = {str(node_id) for node_id in suspicious_node_ids}
        intersection = [
            str(node_id)
            for node_id in top_10_nodes
            if str(node_id) in suspicious_ids
        ]

        gnn_result = None
        if suspicious_key:
            suspicious_prefix = suspicious_key.removesuffix("_suspicious_node_ids")
            gnn_result = execution_data.get(f"{suspicious_prefix}_original_result")
        if not isinstance(gnn_result, dict):
            gnn_result = execution_data.get("original_result")

        if "betweenness" in question_lower:
            ranking_algorithm = "betweenness_centrality"
        elif "pagerank" in question_lower:
            ranking_algorithm = "pagerank"
        else:
            ranking_algorithm = "ranking_algorithm"

        if "graphsage" in question_lower:
            gnn_algorithm = "graphsage_node_classification"
        elif re.search(r"\bgat\b", question_lower):
            gnn_algorithm = "gat_node_classification"
        elif re.search(r"\bgcn\b", question_lower):
            gnn_algorithm = "gcn_node_classification"
        else:
            gnn_algorithm = "gnn_node_classification"

        gnn_metrics = {}
        if isinstance(gnn_result, dict):
            for field in (
                "backbone",
                "test_accuracy",
                "final_loss",
                "device",
                "gpu_kernel_ms",
                "task_wall_s",
                "peak_memory_bytes",
                "num_layers",
                "num_classes",
                "num_features",
                "train_nodes",
                "test_nodes",
                "suspicious_count",
            ):
                if field in gnn_result:
                    gnn_metrics[field] = gnn_result[field]

        result = {
            "ranking_algorithm": ranking_algorithm,
            "ranking_top_10": dict(top_10_nodes),
            "gnn_algorithm": gnn_algorithm,
            "gnn_metrics": gnn_metrics,
            "intersection": intersection,
            "intersection_count": len(intersection),
        }
        legacy_page_rank_gcn = (
            ranking_algorithm == "pagerank"
            and gnn_algorithm
            in {"gcn_node_classification", "gnn_node_classification"}
        )
        if legacy_page_rank_gcn:
            # Additive generic fields make new workflows self-describing while
            # these aliases keep existing PageRank+GCN result consumers valid.
            result["pagerank_top_10"] = dict(top_10_nodes)
            result["gcn_metrics"] = dict(gnn_metrics)

        output_schema = {
            "description": "Combined graph ranking and GNN workflow results",
            "type": "dict",
            "fields": {
                "ranking_algorithm": {
                    "type": "str",
                    "field_description": "Graph ranking algorithm identifier",
                },
                "ranking_top_10": {
                    "type": "dict",
                    "field_description": "Ten highest graph-ranking account scores",
                },
                "gnn_algorithm": {
                    "type": "str",
                    "field_description": "GNN node-classification algorithm identifier",
                },
                "gnn_metrics": {
                    "type": "dict",
                    "field_description": "GNN accuracy, loss, device, and resource metrics",
                },
                "intersection": {
                    "type": "list",
                    "field_description": "Ranking Top-10 IDs predicted suspicious by the GNN",
                },
                "intersection_count": {
                    "type": "int",
                    "field_description": "Number of IDs in the intersection",
                },
            },
        }
        if legacy_page_rank_gcn:
            output_schema["fields"].update(
                {
                    "pagerank_top_10": {
                        "type": "dict",
                        "field_description": "Legacy PageRank Top-10 alias",
                    },
                    "gcn_metrics": {
                        "type": "dict",
                        "field_description": "Legacy GCN metrics alias",
                    },
                }
            )
        code_result_value = {
            "algorithm": "deterministic_dependency_aggregation",
            "success": True,
            "result": result,
            "error": None,
            "summary": "Combined existing workflow outputs without rerunning graph algorithms.",
        }
        return output_schema, code_result_value

    @staticmethod
    def _compact_result_for_final_report(result: Any) -> Any:
        """Remove bulky machine-readable fields from the final LLM prompt.

        Workflow outputs remain unchanged; only the copy passed to the final
        Markdown reporter is compacted. Large ID lists have already served
        their computational purpose in downstream deterministic steps and can
        make a small local model spend minutes evaluating irrelevant tokens.
        """
        if not isinstance(result, dict):
            return result

        compact_result = dict(result)
        original_result = compact_result.pop("original_result", None)
        if isinstance(original_result, dict):
            compact_result["original_result_count"] = len(original_result)
            numeric_values = [
                value
                for value in original_result.values()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
            ]
            if len(numeric_values) == len(original_result):
                compact_result["original_result_sum"] = sum(numeric_values)

        for field_key, field_value in list(compact_result.items()):
            if isinstance(field_value, (list, tuple, set)) and len(field_value) > 100:
                compact_result.pop(field_key)
                compact_result[f"{field_key}_count"] = len(field_value)

        return compact_result

    @staticmethod
    def _deterministic_ranking_report(
        analysis_blocks: Dict[str, Dict[str, Any]],
    ) -> Optional[str]:
        """Render an already-computed ranking aggregation without another LLM call.

        A passive final DAG step contains every value needed for the report.
        Sending it through a thinking model adds queueing and can yield an empty
        response when the thinking tokens consume the output budget.
        """

        def markdown_cell(value: Any) -> str:
            return str(value).replace("|", "\\|").replace("\n", " ")

        for block in reversed(list(analysis_blocks.values())):
            tool_payload = block.get("tool_result")
            if not isinstance(tool_payload, dict):
                continue
            result = tool_payload.get("result")
            if not isinstance(result, dict):
                continue
            rankings = result.get("top_10_results")
            if not isinstance(rankings, dict) or not rankings:
                continue
            if not all(isinstance(nodes, dict) for nodes in rankings.values()):
                continue

            lines = ["# Graph analysis result", ""]
            for ranking_name, nodes in rankings.items():
                step_match = re.match(r"step_(\d+)_top_10_nodes$", str(ranking_name))
                step_id = step_match.group(1) if step_match else ""
                question = str(analysis_blocks.get(step_id, {}).get("question", ""))
                algorithm_match = re.search(r"run\s+`([^`]+)`", question, re.IGNORECASE)
                algorithm = algorithm_match.group(1) if algorithm_match else str(ranking_name)
                lines.extend(
                    [
                        f"## Step {step_id}: `{markdown_cell(algorithm)}` top 10"
                        if step_id
                        else f"## `{markdown_cell(algorithm)}` top 10",
                        "",
                        "| Rank | Account ID | Score |",
                        "|---:|---|---:|",
                    ]
                )
                ordered_nodes = sorted(
                    nodes.items(),
                    key=lambda item: (
                        item[1]
                        if isinstance(item[1], (int, float))
                        and not isinstance(item[1], bool)
                        else float("-inf")
                    ),
                    reverse=True,
                )
                lines.extend(
                    f"| {rank} | `{markdown_cell(node_id)}` | {markdown_cell(score)} |"
                    for rank, (node_id, score) in enumerate(ordered_nodes, start=1)
                )
                lines.append("")

            if len(rankings) >= 2:
                intersection = result.get("intersection", [])
                if not isinstance(intersection, (list, tuple, set)):
                    intersection = []
                intersection_values = list(intersection)
                intersection_count = result.get(
                    "intersection_count", len(intersection_values)
                )
                rendered_ids = ", ".join(
                    f"`{markdown_cell(node_id)}`" for node_id in intersection_values
                )
                lines.extend(
                    [
                        "## Account-ID intersection",
                        "",
                        f"- Count: **{markdown_cell(intersection_count)}**",
                        f"- IDs: {rendered_ids or 'None'}",
                        "",
                        "## Summary",
                        "",
                        (
                            f"Computed {len(rankings)} top-ten rankings. "
                            f"Their account-ID intersection contains "
                            f"{markdown_cell(intersection_count)} account(s)."
                        ),
                    ]
                )
            else:
                lines.extend(
                    [
                        "## Summary",
                        "",
                        "Computed one top-ten graph ranking from the returned scores.",
                    ]
                )
            return "\n".join(lines)

        branch_rankings: Dict[str, Dict[Any, Any]] = {}
        for step_id, block in analysis_blocks.items():
            tool_payload = block.get("tool_result")
            if not isinstance(tool_payload, dict):
                continue
            result = tool_payload.get("result")
            if not isinstance(result, dict):
                continue
            top_nodes = result.get("top_10_nodes")
            if isinstance(top_nodes, dict) and top_nodes:
                branch_rankings[f"step_{step_id}_top_10_nodes"] = top_nodes

        if branch_rankings:
            node_sets = [set(nodes) for nodes in branch_rankings.values()]
            intersection = (
                sorted(set.intersection(*node_sets), key=str)
                if len(node_sets) >= 2
                else []
            )
            reconstructed_blocks = dict(analysis_blocks)
            reconstructed_blocks["deterministic_aggregation"] = {
                "tool_result": {
                    "result": {
                        "top_10_results": branch_rankings,
                        "intersection": intersection,
                        "intersection_count": len(intersection),
                    }
                }
            }
            return Scheduler._deterministic_ranking_report(reconstructed_blocks)
        return None

    @staticmethod
    def _deterministic_top_ten_post_processing(
        step: WorkflowStep,
    ) -> Optional[Dict[str, Any]]:
        """Return validated Top-10 code for score-mapping algorithms."""
        score_mapping_algorithms = {
            "pagerank",
            "degree_centrality",
            "in_degree_centrality",
            "out_degree_centrality",
            "closeness_centrality",
            "betweenness_centrality",
            "eigenvector_centrality",
            "katz_centrality",
            "harmonic_centrality",
            "load_centrality",
        }
        question = (step.question or "").lower()
        requests_top_ten = bool(
            re.search(r"\b(top[- ]?10|ten\s+(?:accounts|nodes|highest))\b", question)
            or ("ten" in question and "highest-scoring" in question)
            or re.search(r"(?:排名)?前\s*10(?:\s*(?:名|个|的))?", question)
        )
        if step.graph_algorithm not in score_mapping_algorithms or not requests_top_ten:
            return None

        return {
            "code": (
                "def process(data):\n"
                "    top_10 = dict(list(sorted(data.items(), "
                "key=lambda item: item[1], reverse=True))[:10])\n"
                "    return {\n"
                "        'original_result': data,\n"
                "        'top_10_nodes': top_10,\n"
                "    }"
            ),
            "is_calculate": True,
            "backend_result_requirement": {"mode": "topk", "k": 10},
            "output_schema": {
                "description": "Validated top-ten node-score ranking",
                "type": "dict",
                "fields": {
                    "original_result": {
                        "type": "dict",
                        "field_description": (
                            "Backend-returned node-to-score mapping; complete in "
                            "full mode and compact in backend Top-K mode"
                        ),
                    },
                    "top_10_nodes": {
                        "type": "dict",
                        "field_description": "Ten nodes with the highest scores",
                    },
                },
            },
        }

    @staticmethod
    def _parameters_with_backend_result_requirement(
        parameters: Dict[str, Any],
        post_processing_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Inject internal compact-result controls only for terminal Top-K work."""
        prepared = dict(parameters or {})
        mode = os.getenv("YIGRAPH_NATIVE_RESULT_MODE", "full").strip().lower()
        if mode not in {"full", "topk"}:
            raise ValueError("YIGRAPH_NATIVE_RESULT_MODE must be full or topk")
        requirement = (post_processing_info or {}).get(
            "backend_result_requirement"
        ) or {}
        if mode == "topk" and requirement.get("mode") == "topk":
            top_k = requirement.get("k")
            if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
                raise ValueError("backend Top-K requirement must use non-negative k")
            prepared["yigraph_result_mode"] = "topk"
            prepared["yigraph_top_k"] = top_k
        return prepared

    def _explicit_algorithm_request_segment(
        self,
        query: str,
        algorithm_id: str,
    ) -> Optional[str]:
        """Recover one algorithm's exact clause from a multi-branch request.

        The LLM still decides the DAG topology, but explicit algorithm names and
        scalar parameters are hard user constraints. Reusing their original
        clause prevents a planner paraphrase from dropping ``k=...`` or moving
        parameters between independent branches.
        """
        if not query or not algorithm_id:
            return None
        pieces = re.split(
            r"(?<=[.!?])\s+|(?<=[。！？])\s*|(?=\bStep\s+\d+\s*:)",
            query,
            flags=re.IGNORECASE,
        )
        algorithm_pattern = re.compile(
            rf"(?<![A-Za-z0-9_])`?{re.escape(algorithm_id)}`?(?![A-Za-z0-9_])",
            flags=re.IGNORECASE,
        )
        candidates = []
        for piece in pieces:
            piece = piece.strip()
            if not piece or not algorithm_pattern.search(piece):
                continue
            if self._explicit_algorithms_from_query(piece) == [algorithm_id]:
                candidates.append(piece)
        if candidates:
            return max(candidates, key=lambda piece: piece.count("="))

        # Chinese compact prompts commonly put multiple algorithms in one
        # sentence, each followed by its own full-width parenthesized parameter
        # list. Recover only the target name and its adjacent parameter group so
        # scalar settings cannot leak from one branch into another.
        aliases = {
            "betweenness_centrality": ("介数中心性", "中介中心性"),
        }
        names = (algorithm_id, *aliases.get(algorithm_id, ()))
        name_pattern = re.compile(
            "|".join(
                rf"(?<![A-Za-z0-9_])`?{re.escape(name)}`?(?![A-Za-z0-9_])"
                if name.isascii()
                else re.escape(name)
                for name in names
            ),
            flags=re.IGNORECASE,
        )
        match = name_pattern.search(query)
        if not match:
            return None
        end = match.end()
        while end < len(query) and query[end].isspace():
            end += 1
        if end < len(query) and query[end] in "(（":
            opening = query[end]
            closing = ")" if opening == "(" else "）"
            close_index = query.find(closing, end + 1)
            if close_index >= 0:
                end = close_index + 1
        else:
            delimiter = re.search(r"[，,；;。！？]|\s+(?:and|then)\s+", query[end:])
            end = end + delimiter.start() if delimiter else len(query)
        constraint_span = query[match.start():end].strip()
        return (
            f"Run `{algorithm_id}` exactly once using these explicit constraints: "
            f"{constraint_span}; return the top 10 node scores."
        )

    @staticmethod
    def _validated_explicit_betweenness_parameters(
        question: str,
        edge_schema: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        """Parse explicit NetworkX betweenness settings without LLM guessing.

        The deterministic path is enabled only when the question contains a
        parameter assignment or explicitly requests exact/no-sampling
        computation.  Unspecified fields then use NetworkX's documented
        defaults, so ordinary unconstrained requests retain the existing LLM
        parameter-extraction path.
        """
        question = question or ""
        parameter_names = ("k", "normalized", "weight", "endpoints", "seed")
        has_assignment = any(
            re.search(rf"\b{parameter_name}\s*=", question, flags=re.IGNORECASE)
            for parameter_name in parameter_names
        )
        requests_exact = bool(
            re.search(
                r"\bexact(?:\s+computation)?\b.*\bwithout\s+(?:node\s+)?sampling\b",
                question,
                flags=re.IGNORECASE,
            )
        )
        if not has_assignment and not requests_exact:
            return None

        def assigned_value(name: str) -> Optional[str]:
            match = re.search(
                rf"\b{re.escape(name)}\s*=\s*`?"
                r"(?P<value>'[^']*'|\"[^\"]*\"|[^`,;\s，、。；：)）]+)`?",
                question,
                flags=re.IGNORECASE,
            )
            if not match:
                return None
            return (
                match.group("value")
                .strip()
                .strip("'\"")
                .rstrip(".,:!?，、。；：！？")
            )

        def nullable_int(name: str, default: Optional[int]) -> Optional[int]:
            raw_value = assigned_value(name)
            if raw_value is None:
                return default
            if raw_value.lower() in {"none", "null"}:
                return None
            if not re.fullmatch(r"[+-]?\d+", raw_value):
                raise ValueError(f"{name} must be an integer or None")
            value = int(raw_value)
            if value < 0 or (name == "k" and value == 0):
                qualifier = "positive" if name == "k" else "non-negative"
                raise ValueError(f"{name} must be {qualifier} or None")
            return value

        def boolean(name: str, default: bool) -> bool:
            raw_value = assigned_value(name)
            if raw_value is None:
                return default
            normalized_value = raw_value.lower()
            if normalized_value not in {"true", "false"}:
                raise ValueError(f"{name} must be True or False")
            return normalized_value == "true"

        raw_weight = assigned_value("weight")
        if raw_weight is None or raw_weight.lower() in {"none", "null"}:
            weight = None
        else:
            weight = raw_weight
            if weight not in edge_schema:
                raise ValueError(
                    f"weight must be None or a valid edge field; got {weight!r}"
                )

        return {
            "k": nullable_int("k", None),
            "normalized": boolean("normalized", True),
            "weight": weight,
            "endpoints": boolean("endpoints", False),
            "seed": nullable_int("seed", None),
        }

    @staticmethod
    def _validated_explicit_pagerank_parameters(
        question: str,
        edge_schema: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        """Parse explicit scalar PageRank settings without an LLM round trip.

        Personalized vectors still use the existing extraction path because a
        natural-language mapping cannot be parsed safely with scalar rules.
        """
        question = question or ""
        parameter_names = (
            "alpha",
            "personalization",
            "max_iter",
            "tol",
            "nstart",
            "weight",
            "dangling",
        )
        if not any(
            re.search(rf"\b{parameter_name}\s*=", question, flags=re.IGNORECASE)
            for parameter_name in parameter_names
        ):
            return None

        def assigned_value(name: str) -> Optional[str]:
            match = re.search(
                rf"\b{re.escape(name)}\s*=\s*`?"
                r"(?P<value>'[^']*'|\"[^\"]*\"|[^`,;\s，、。；：)）]+)`?",
                question,
                flags=re.IGNORECASE,
            )
            return (
                match.group("value")
                .strip()
                .strip("'\"")
                .rstrip(".,:!?，、。；：！？")
                if match
                else None
            )

        def positive_float(name: str, default: float) -> float:
            raw_value = assigned_value(name)
            if raw_value is None:
                return default
            try:
                value = float(raw_value)
            except ValueError as exception:
                raise ValueError(f"{name} must be numeric") from exception
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            return value

        raw_max_iter = assigned_value("max_iter")
        if raw_max_iter is None:
            max_iter = 100
        elif not re.fullmatch(r"[+]?[0-9]+", raw_max_iter):
            raise ValueError("max_iter must be a positive integer")
        else:
            max_iter = int(raw_max_iter)
            if max_iter < 1:
                raise ValueError("max_iter must be a positive integer")

        alpha = positive_float("alpha", 0.85)
        if alpha > 1.0:
            raise ValueError("alpha must be at most 1.0")

        for mapping_name in ("personalization", "nstart", "dangling"):
            raw_value = assigned_value(mapping_name)
            if raw_value is not None and raw_value.lower() not in {"none", "null"}:
                return None

        raw_weight = assigned_value("weight")
        if raw_weight is None or raw_weight.lower() in {"none", "null"}:
            weight = None
        else:
            weight = raw_weight
            if weight not in edge_schema:
                raise ValueError(
                    f"weight must be None or a valid edge field; got {weight!r}"
                )

        return {
            "alpha": alpha,
            "personalization": None,
            "max_iter": max_iter,
            "tol": positive_float("tol", 1.0e-6),
            "nstart": None,
            "weight": weight,
            "dangling": None,
        }

    def _task_type_for_algorithm(self, algorithm_id: str) -> Optional[str]:
        """Resolve the knowledge-base task type containing an algorithm."""
        if not self.expert_search_engine:
            return None
        for task_type_id, task_data in self.expert_search_engine.task_index.items():
            if algorithm_id in (task_data.get("algorithm") or []):
                return task_type_id
        return None

    def _resolve_expert_algorithm(self, requested_algorithm: str) -> Optional[str]:
        if not self.expert_search_engine or not self.expert_search_engine.algo_index:
            return None

        algo_index = self.expert_search_engine.algo_index
        direct_name = (requested_algorithm or "").strip()
        if direct_name in algo_index:
            return direct_name

        lowered_map = {
            aid.lower(): aid
            for aid in algo_index.keys()
            if isinstance(aid, str)
        }
        if direct_name.lower() in lowered_map:
            return lowered_map[direct_name.lower()]

        normalized_target = self._normalize_algorithm_token(direct_name)
        for algo_id in algo_index.keys():
            if not isinstance(algo_id, str):
                continue
            if self._normalize_algorithm_token(algo_id) == normalized_target:
                return algo_id
        return None

    def _suggest_algorithms(self, requested_algorithm: str, limit: int = 5) -> List[str]:
        if not self.expert_search_engine or not self.expert_search_engine.algo_index:
            return []

        candidate_algorithms = [
            aid for aid in self.expert_search_engine.algo_index.keys()
            if isinstance(aid, str)
        ]

        direct_matches = difflib.get_close_matches(
            requested_algorithm, candidate_algorithms, n=limit, cutoff=0.45
        )
        if direct_matches:
            return direct_matches

        normalized_candidates = {
            self._normalize_algorithm_token(aid): aid for aid in candidate_algorithms
        }
        normalized_matches = difflib.get_close_matches(
            self._normalize_algorithm_token(requested_algorithm),
            list(normalized_candidates.keys()),
            n=limit,
            cutoff=0.45
        )
        return [normalized_candidates[key] for key in normalized_matches]

    def _parse_expert_dag_instruction(self, expert_instruction: str) -> Tuple[Dict[str, Any], Dict[str, str], List[Dict[str, Any]], str]:
        normalized_instruction = (expert_instruction or "").strip()
        if not normalized_instruction:
            raise ValueError("Expert mode input cannot be empty")

        algorithm_library_info = self._get_algorithm_library_info()
        dataset_info = self._get_graph_schema_summary()
        payload = self.reasoner.plan_expert_subqueries_with_algorithms(
            expert_instruction=normalized_instruction,
            algorithm_library_info=algorithm_library_info,
            dataset_info=dataset_info,
        )

        if not isinstance(payload, dict):
            raise ValueError("Expert mode parse failed: LLM did not return a valid subqueries structure")

        subqueries = payload.get("subqueries")
        if not isinstance(subqueries, list) or not subqueries:
            raise ValueError("Expert mode input missing subqueries list")

        normalized_subqueries = []
        algorithm_hints: Dict[str, str] = {}
        missing_algorithm_subqueries: List[str] = []

        for idx, item in enumerate(subqueries, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"subqueries[{idx}] must be an object")

            query_id = str(item.get("id", f"q{idx}")).strip() or f"q{idx}"
            question = str(item.get("query") or item.get("question") or "").strip()
            if not question:
                raise ValueError(f"subqueries[{idx}] missing query/question")

            depends_on = item.get("depends_on", [])
            if depends_on is None:
                depends_on = []
            if not isinstance(depends_on, list):
                raise ValueError(f"subqueries[{idx}].depends_on must be a list")

            normalized_subqueries.append({
                "id": query_id,
                "query": question,
                "depends_on": [str(dep).strip() for dep in depends_on if str(dep).strip()]
            })

            requested_algorithm = (
                item.get("algorithm")
                or item.get("graph_algorithm")
                or item.get("algo")
            )
            if requested_algorithm is not None and str(requested_algorithm).strip():
                algorithm_hints[query_id] = str(requested_algorithm).strip()
            else:
                missing_algorithm_subqueries.append(query_id)

        if missing_algorithm_subqueries:
            raise ValueError(
                "Expert mode requires each subquery to have an algorithm field; missing: "
                + ", ".join(missing_algorithm_subqueries)
            )

        raw_adjustments = (
            payload.get("instruction_algorithm_adjustments")
            or payload.get("algorithm_adjustments")
            or []
        )
        normalized_adjustments: List[Dict[str, Any]] = []
        if isinstance(raw_adjustments, list):
            for item in raw_adjustments:
                if not isinstance(item, dict):
                    continue
                mentioned_algorithm = str(item.get("mentioned_algorithm") or "").strip()
                if not mentioned_algorithm:
                    continue
                replacement_algorithm_raw = str(item.get("replacement_algorithm") or "").strip()
                recommendations_raw = item.get("recommendations") or []
                recommendations = []
                if isinstance(recommendations_raw, list):
                    recommendations = [
                        str(rec).strip()
                        for rec in recommendations_raw
                        if str(rec).strip()
                    ][:5]
                reason = str(item.get("reason") or "").strip()

                normalized_adjustments.append({
                    "mentioned_algorithm": mentioned_algorithm,
                    "replacement_algorithm": replacement_algorithm_raw or None,
                    "recommendations": recommendations,
                    "reason": reason,
                })

        adjustment_summary = str(
            payload.get("instruction_algorithm_adjustment_summary")
            or payload.get("algorithm_adjustment_summary")
            or ""
        ).strip()

        return {"subqueries": normalized_subqueries}, algorithm_hints, normalized_adjustments, adjustment_summary

    def _build_dag_from_expert_instruction(self, expert_instruction: str) -> Dict[str, Any]:
        subquery_plan, algorithm_hints, instruction_adjustments, adjustment_summary = self._parse_expert_dag_instruction(expert_instruction)
        self.build_dag_from_subquery_plan(subquery_plan)

        query_text_map = {
            subquery["id"]: subquery["query"]
            for subquery in subquery_plan.get("subqueries", [])
        }

        validation: Dict[str, Any] = {
            "provided_algorithms": algorithm_hints,
            "applied_algorithms": {},
            "unsupported_algorithms": [],
            "missing_step_ids": [],
            "unsupported_step_ids": [],
        }

        for query_id, requested_algorithm in algorithm_hints.items():
            step_id = self.query_id_mapping.get(query_id)
            if step_id is None:
                validation["missing_step_ids"].append(query_id)
                continue

            resolved_algorithm = self._resolve_expert_algorithm(requested_algorithm)
            if resolved_algorithm is None:
                validation["unsupported_algorithms"].append({
                    "query_id": query_id,
                    "query": query_text_map.get(query_id, ""),
                    "requested_algorithm": requested_algorithm,
                    "suggestions": self._suggest_algorithms(requested_algorithm),
                })
                validation["unsupported_step_ids"].append(step_id)
                continue

            step = self.dag.steps[step_id]
            step.task_type = GraphAnalysisType.GRAPH_ALGORITHM
            step.graph_algorithm = resolved_algorithm
            validation["applied_algorithms"][query_id] = resolved_algorithm

        validation["instruction_algorithm_adjustments"] = instruction_adjustments
        validation["instruction_algorithm_adjustment_summary"] = adjustment_summary

        return validation

    def _execute_graph_expert_mode(self, expert_instruction: str) -> Dict[str, Any]:
        """
        Expert mode:
        - Expert provides high-quality instruction in natural language
        - Scheduler builds DAG as instructed
        - Validate requested algorithms against algorithm library boundary
        """
        try:
            validation = self._build_dag_from_expert_instruction(expert_instruction)
            unsupported_step_ids = set(validation.get("unsupported_step_ids", []))

            self._find_algorithm(
                respect_preassigned=True,
                skip_step_ids=unsupported_step_ids
            )
            self.dag.print_dag_info()

            dag_info = self.dag.get_dag_info()
            has_out_of_boundary_algorithms = bool(validation.get("unsupported_algorithms")) or bool(validation.get("missing_step_ids"))

            if has_out_of_boundary_algorithms:
                return {
                    "message": "Expert DAG built, but algorithms outside the library boundary were detected; please fix before starting analysis.",
                    "dag_info": dag_info,
                    "algorithm_validation": {
                        "provided_algorithms": validation.get("provided_algorithms", {}),
                        "applied_algorithms": validation.get("applied_algorithms", {}),
                        "unsupported_algorithms": validation.get("unsupported_algorithms", []),
                        "missing_step_ids": validation.get("missing_step_ids", []),
                        "instruction_algorithm_adjustments": validation.get("instruction_algorithm_adjustments", []),
                    },
                    "can_start_analysis": False
                }

            instruction_adjustments = validation.get("instruction_algorithm_adjustments", [])
            adjustment_message = str(validation.get("instruction_algorithm_adjustment_summary") or "").strip()
            base_message = "Expert DAG built as instructed"
            if adjustment_message:
                base_message = f"{base_message}. {adjustment_message}"

            return {
                "message": base_message,
                "dag_info": dag_info,
                "algorithm_validation": {
                    "provided_algorithms": validation.get("provided_algorithms", {}),
                    "applied_algorithms": validation.get("applied_algorithms", {}),
                    "unsupported_algorithms": [],
                    "missing_step_ids": [],
                    "instruction_algorithm_adjustments": instruction_adjustments,
                },
                "can_start_analysis": True
            }
        except Exception as e:
            logger.error(f"Expert mode build failed: {e}", exc_info=True)
            return {
                "error": f"Expert mode build failed: {str(e)}",
                "input_hint": "Enter expert instructions in natural language; the system will generate subqueries."
            }

    async def expert_modify_dag(
        self,
        modification_request: str,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> Dict[str, Any]:
        """
        Interact mode: modify DAG per user request.

        Args:
            modification_request: User modification request (natural language).
            callback: Optional callback for streaming events
                (subproblems after revision / algorithm_selected per step).

        Returns:
            Dict with updated DAG info.
        """
        if not self.dag:
            return {
                "error": "DAG not built yet; please enter a question to generate the DAG first."
            }

        try:
            await call_reasoner_async(
                self.reasoner,
                self.dag.modify_dag,
                self.reasoner,
                modification_request,
                operation_name="modify_dag",
            )
            # 流式下发修改后的子问题列表
            if callback:
                subquery_plan = self.dag.get_subquery_plan()
                if isinstance(subquery_plan, dict) and subquery_plan.get("subqueries"):
                    callback({
                        "type": "result",
                        "contentType": "subproblems",
                        "content": {"subqueries": subquery_plan.get("subqueries", [])},
                    })
            await call_reasoner_async(
                self.reasoner,
                self._find_algorithm,
                callback=callback,
                operation_name="find_algorithm",
            )
            dag_info = self.dag.get_dag_info()
            return {
                "message": "DAG updated.",
                "dag_info": dag_info
            }
        except Exception as e:
            logger.error(f"DAG modification failed: {e}", exc_info=True)
            return {
                "error": f"DAG modification failed: {str(e)}"
            }

    async def expert_start_analysis(self) -> str:
        """
        Interact/expert mode: start analysis.

        Returns:
            Analysis result string.
        """
        if not self.dag:
            return "❌ Error: DAG not built yet; please enter a question to generate the DAG first."
                
        await call_reasoner_async(
            self.reasoner,
            self.dag.refresh_data_dependency,
            self.reasoner,
            operation_name="refresh_data_dependency",
        )
        self.dag.print_data_dependency()
        print("✅ DAG build and algorithm selection done; starting computation")
        return await self._run_algorithm_pipeline2()

    async def _execute_graph_rag(self, query: str) -> str:
        """Execute GraphRAG retrieval + generation pipeline."""
        if not self.current_dataset:
            return "⚠️ No analysis data selected; please set the analysis target first."
        if self.graph_rag_engine is None:
            return "❌ GraphRAG is not initialized."
        try:
            nodes, retrieve_info = self.graph_rag_engine.retrieve(query)
            logger.info(f"GraphRAG retrieve info: {retrieve_info}")
            if not nodes:
                return "❌ GraphRAG retrieval returned empty context."
            response = await call_reasoner_async(
                self.reasoner,
                self.graph_rag_engine.generation,
                query,
                nodes,
                operation_name="graph_rag_generation",
            )
            return str(response)
        except Exception as e:
            logger.error(f"GraphRAG execution failed: {e}", exc_info=True)
            return f"❌ GraphRAG execution failed: {str(e)}"
            
    async def _execute_rag(self, query: str) -> str:
        """
        Execute RAG query
        
        Uses self.current_dataset (original text dataset config, never changes)
        For text datasets, current_dataset is the first file config from the list
        """
        if not self.current_dataset:
            return "⚠️ No analysis data selected; please set the analysis target first."
        
        if self.dataset_manager.get_dataset_original_type(self.current_dataset_name) != "text":
            return f"❌ Error: RAG requires text data; current dataset type is {self.current_dataset.type}"
        
        file_paths = [config.schema.path for config in self.current_dataset]

        if not self.rag_engine._initialized:
            self.rag_engine.initialize(db_name=self.current_dataset_name, file_paths=file_paths)

        retrieved_context, _ = self.rag_engine.retrieve(query)

        prompt = rag_prompt.format(context=retrieved_context, query=query)

        return await call_reasoner_async(
            self.reasoner,
            self.reasoner.generate_response,
            prompt,
            operation_name="rag_generation",
        )

    async def _execute_graph_query(self, query: str) -> str:
        """
        Execute graph query via computing_engine.

        Args:
            query: User query.

        Returns:
            Query result string.
        """
        try:
            result = await call_reasoner_async(
                self.reasoner,
                self.computing_engine.execute_graph_query,
                query,
                operation_name="graph_query",
            )
            
            if result.get("success"):
                results = result.get("results", [])
                count = result.get("count", 0)
                query_type = result.get("query_type", "unknown")
                
                response = f"✅ Graph query succeeded!\n"
                response += f"Query type: {query_type}\n"
                response += f"Result count: {count}\n\n"
                
                if count > 0:
                    response += "Results:\n"
                    for i, item in enumerate(results[:10], 1):
                        serializable_item = self._convert_neo4j_to_dict(item)
                        response += f"{i}. {json.dumps(serializable_item, ensure_ascii=False, indent=2)}\n"
                    
                    if count > 10:
                        response += f"\n... {count - 10} more results not shown"
                else:
                    response += "No matching results"
                
                return response
            else:
                error_msg = result.get("error", "Unknown error")
                return f"❌ Graph query failed: {error_msg}"
                
        except Exception as e:
            logger.error(f"Graph query execution failed: {e}", exc_info=True)
            return f"❌ Graph query execution failed: {str(e)}"
    
    def _convert_neo4j_to_dict(self, obj):
        """
        Convert Neo4j objects (Node, Relationship, Path) to JSON-serializable dicts.

        Args:
            obj: Neo4j object or plain object.

        Returns:
            Serializable dict or original object.
        """
        if hasattr(obj, 'labels') and hasattr(obj, 'id') and callable(getattr(obj, 'items', None)):
            return {
                'id': obj.id,
                'labels': list(obj.labels),
                'properties': dict(obj)
            }
        elif hasattr(obj, 'type') and hasattr(obj, 'id') and callable(getattr(obj, 'items', None)):
            return {
                'id': obj.id,
                'type': obj.type,
                'start_node': obj.start_node.id if hasattr(obj, 'start_node') else None,
                'end_node': obj.end_node.id if hasattr(obj, 'end_node') else None,
                'properties': dict(obj)
            }
        elif hasattr(obj, 'nodes') and hasattr(obj, 'relationships'):
            return {
                'nodes': [self._convert_neo4j_to_dict(node) for node in obj.nodes],
                'relationships': [self._convert_neo4j_to_dict(rel) for rel in obj.relationships]
            }
        elif isinstance(obj, dict):
            return {k: self._convert_neo4j_to_dict(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_neo4j_to_dict(item) for item in obj]
        else:
            return obj

    def build_dag_from_subquery_plan(
        self,
        subquery_plan: Dict[str, Any]
    ) -> GraphWorkflowDAG:
        """
        Build DAG from JSON subquery plan.

        Args:
            subquery_plan: Subquery plan, format:
                {"subqueries": [{"id": "q1", "query": "...", "depends_on": ["q0"]}, ...]}

        Returns:
            GraphWorkflowDAG instance.

        Raises:
            ValueError: If input format is invalid or has circular dependencies.
        """
        self.dag = GraphWorkflowDAG()
        query_id_to_step_id = self.dag.build_from_subquery_plan(subquery_plan)
        logger.info(f"✅ DAG built; topological order: {self.dag.topological_order()}")
        self.query_id_mapping = query_id_to_step_id

        return self.dag


    def _get_algorithm_library_info(self) -> str:
        """
        Extract algorithm library information from expert_search_engine's knowledge base.
        
        Returns:
            Formatted string containing task types and their algorithms
        """
        if not self.expert_search_engine:
            return "Algorithm library not available"
        
        task_index = self.expert_search_engine.task_index
        algo_index = self.expert_search_engine.algo_index
        
        if not task_index or not algo_index:
            return "Algorithm library not loaded"
        
        library_info = []
        for task_id, task_data in task_index.items():
            task_type = task_data.get("task_type", "Unknown")
            description = task_data.get("description", "")
            algorithms = task_data.get("algorithm", [])
            
            # Get algorithm names
            algo_names = []
            for algo_id in algorithms[:5]:  # Limit to first 5 for brevity
                if algo_id in algo_index:
                    algo_names.append(algo_id)
            
            if algorithms:
                algo_list = ", ".join(algo_names)
                if len(algorithms) > 5:
                    algo_list += f" (and {len(algorithms) - 5} more)"
                library_info.append(
                    f"- **{task_type}**: {description}\n  Algorithms: {algo_list}"
                )
        
        return "\n".join(library_info)
    
    def _get_graph_schema_summary(self) -> Optional[str]:
        """
        Get a summary of the current graph dataset schema.
        
        Returns:
            Formatted string with dataset schema information, or None if not available
        """
        if not self.current_graph_dataset:
            return None
        
        try:
            schema_info = []
            schema_info.append(f"Dataset: {self.current_dataset_name}")
            
            # Graph properties
            if hasattr(self.current_graph_dataset.schema, 'graph'):
                graph_props = self.current_graph_dataset.schema.graph
                graph_type = []
                if graph_props.directed:
                    graph_type.append("Directed")
                else:
                    graph_type.append("Undirected")
                if graph_props.heterogeneous:
                    graph_type.append("Heterogeneous")
                if graph_props.weighted:
                    graph_type.append("Weighted")
                schema_info.append(f"Graph Type: {', '.join(graph_type)}")
            
            # Vertex types
            if hasattr(self.current_graph_dataset.schema, 'vertex'):
                vertex_types = [v.type for v in self.current_graph_dataset.schema.vertex]
                schema_info.append(f"Vertex Types: {', '.join(vertex_types)}")
            
            # Edge types
            if hasattr(self.current_graph_dataset.schema, 'edge'):
                edge_types = [e.type for e in self.current_graph_dataset.schema.edge]
                schema_info.append(f"Edge Types: {', '.join(edge_types)}")
            
            return "\n".join(schema_info)
        except Exception as e:
            logger.warning(f"Failed to get graph schema summary: {e}")
            return None

    def _build_dag_from_query(
        self,
        query: str,
        decompose: bool = True,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> GraphWorkflowDAG:
        """
        Convert user query to DAG, including query rewrite.

        Args:
            query: User query.
            decompose: Whether to decompose the query.
            callback: Optional callback for streaming events
                (thinking text after rewrite / subproblems after decomposition).

        Returns:
            Built DAG.
        """
        # Step 1: Get algorithm library information
        algorithm_library_info = self._get_algorithm_library_info()
        logger.info("📚 Algorithm library information extracted")
        user_explicit_algorithms = self._explicit_algorithms_from_query(query)
        user_explicit_algorithm = (
            user_explicit_algorithms[0]
            if len(user_explicit_algorithms) == 1
            else None
        )
        algorithm_constraint = user_explicit_algorithm
        if user_explicit_algorithm:
            logger.info(
                "🔒 Explicit algorithm constraint detected: %s",
                user_explicit_algorithm,
            )
        elif user_explicit_algorithms:
            logger.info(
                "🧩 Multi-algorithm workflow detected; preserving DAG planning: %s",
                user_explicit_algorithms,
            )
        
        # Step 2: Get dataset schema information (optional)
        dataset_info = self._get_graph_schema_summary()
        if dataset_info:
            logger.info("📊 Dataset schema information extracted")
        
        # Step 3: Rewrite query with algorithm context
        try:
            if user_explicit_algorithms:
                rewrite_result = {
                    "rewritten_query": query,
                    "reasoning": (
                        "The query already names available algorithms, so semantic "
                        "rewriting is unnecessary and the workflow structure is preserved."
                    ),
                    "mapped_concepts": [
                        {
                            "original_concept": algorithm_id,
                            "mapped_to": algorithm_id,
                            "reason": "Explicit algorithm names are preserved as user constraints.",
                        }
                        for algorithm_id in user_explicit_algorithms
                    ],
                }
                logger.info(
                    "⏭️ Query rewrite skipped: request is already concrete (%s)",
                    user_explicit_algorithms,
                )
            else:
                rewrite_result = self.reasoner.rewrite_query(
                    original_query=query,
                    algorithm_library_info=algorithm_library_info,
                    dataset_info=dataset_info
                )
            
            rewritten_query = rewrite_result.get("rewritten_query", query)
            reasoning = rewrite_result.get("reasoning", "")
            mapped_concepts = rewrite_result.get("mapped_concepts", [])
            print(f"rewritten_query: {rewritten_query}")
            logger.info(f"✍️ Query rewritten successfully")
            logger.info(f"Original query: {query}")
            logger.info(f"Rewritten query: {rewritten_query}")
            logger.info(f"Reasoning: {reasoning}")
            
            if mapped_concepts:
                logger.info("🔗 Concept mappings:")
                for mapping in mapped_concepts:
                    logger.info(f"  - {mapping.get('original_concept')} → {mapping.get('mapped_to')}")

            # An explicit algorithm name is a hard user constraint. The LLM may
            # improve wording, but it must not replace or remove that algorithm.
            rewritten_algorithm = self._explicit_algorithm_from_query(rewritten_query)
            if user_explicit_algorithm and rewritten_algorithm != user_explicit_algorithm:
                logger.warning(
                    "⚠️ Rewritten query violated explicit algorithm constraint "
                    "(%s -> %s); using the original query",
                    user_explicit_algorithm,
                    rewritten_algorithm,
                )
                rewritten_query = query
                reasoning = (
                    f"{reasoning}\nSystem validation kept the explicitly requested "
                    f"algorithm: {user_explicit_algorithm}."
                ).strip()

            # Query rewriting already performs natural-language-to-algorithm
            # mapping. Preserve a unique, knowledge-base-validated mapping as an
            # internal constraint so later LLM stages cannot silently contradict it.
            mapped_algorithm = self._algorithm_from_mapped_concepts(mapped_concepts)
            if not user_explicit_algorithms and mapped_algorithm:
                if rewritten_algorithm and rewritten_algorithm != mapped_algorithm:
                    logger.warning(
                        "⚠️ LLM rewrite produced conflicting algorithm signals "
                        "(query=%s, mapping=%s); leaving resolution to the planner",
                        rewritten_algorithm,
                        mapped_algorithm,
                    )
                else:
                    algorithm_constraint = mapped_algorithm
                    logger.info(
                        "🔒 LLM_ALGORITHM_MAPPING mapped_to=%s validated=true",
                        mapped_algorithm,
                    )

            # Use validated rewritten query for planning.
            query_to_use = rewritten_query
            if algorithm_constraint and not self._explicit_algorithm_from_query(query_to_use):
                query_to_use = (
                    f"{query_to_use.rstrip()} "
                    f"Use the `{algorithm_constraint}` graph algorithm."
                )
                logger.info(
                    "🔗 Added validated algorithm constraint to the internal planning query: %s",
                    algorithm_constraint,
                )
            if user_explicit_algorithms and "<CURRENT_USER_REQUEST>" in query:
                requested = ", ".join(user_explicit_algorithms)
                query_to_use = (
                    f"{query_to_use.rstrip()}\n\n<EXECUTION_CONSTRAINT>"
                    "Only algorithms explicitly requested in CURRENT_USER_REQUEST "
                    f"may be newly executed: {requested}. Algorithm names and results "
                    "inside CONVERSATION_HISTORY are read-only evidence and must not "
                    "create tool calls.</EXECUTION_CONSTRAINT>"
                )

            # 流式下发真实的"理解"文本（改写结果 + 推理依据 + 概念映射）
            if callback:
                parts = [f"已理解问题：{rewritten_query}"]
                if reasoning:
                    parts.append(reasoning)
                if mapped_concepts:
                    pairs = [
                        f"{m.get('original_concept')} → {m.get('mapped_to')}"
                        for m in mapped_concepts
                        if m.get("original_concept")
                    ]
                    if pairs:
                        parts.append("关键概念映射：" + "；".join(pairs))
                callback({
                    "type": "thinking",
                    "contentType": "text",
                    "content": "\n".join(parts) + "\n"
                })

        except Exception as e:
            logger.warning(f"⚠️ Query rewriting failed: {e}, using original query")
            query_to_use = query

        # Step 4: Continue with existing flow (plan subqueries)
        subquery_plan = self.reasoner.plan_subqueries(decompose, query_to_use)
        if len(user_explicit_algorithms) > 1 and isinstance(subquery_plan, dict):
            ordered_algorithms = sorted(
                user_explicit_algorithms,
                key=lambda algorithm_id: query.lower().find(
                    algorithm_id.lower()
                ),
            )
            branch_clauses = {}
            for algorithm_id in ordered_algorithms:
                clause = self._explicit_algorithm_request_segment(
                    query,
                    algorithm_id,
                )
                if (
                    clause
                    and self._explicit_algorithms_from_query(clause)
                    == [algorithm_id]
                ):
                    branch_clauses[algorithm_id] = clause

            raw_subqueries = subquery_plan.get("subqueries")
            if not isinstance(raw_subqueries, list):
                normalized_subqueries = []
                if isinstance(raw_subqueries, dict):
                    if raw_subqueries.get("query") or raw_subqueries.get("question"):
                        normalized_subqueries = [dict(raw_subqueries)]
                    elif raw_subqueries and all(
                        isinstance(item, dict) for item in raw_subqueries.values()
                    ):
                        for item_id, item in raw_subqueries.items():
                            normalized = dict(item)
                            normalized.setdefault("id", str(item_id))
                            normalized_subqueries.append(normalized)

                if not normalized_subqueries and len(branch_clauses) == len(
                    ordered_algorithms
                ):
                    normalized_subqueries = [
                        {
                            "id": f"q{index}",
                            "query": branch_clauses[algorithm_id],
                            "depends_on": [],
                        }
                        for index, algorithm_id in enumerate(
                            ordered_algorithms, start=1
                        )
                    ]
                    aggregation_step = len(normalized_subqueries) + 1
                    aggregation_clause = next(
                        (
                            piece.strip()
                            for piece in re.split(
                                r"(?<=[.!?])\s+|(?=\bStep\s+\d+\b)",
                                query,
                                flags=re.IGNORECASE,
                            )
                            if re.match(
                                rf"\s*Step\s+{aggregation_step}\b",
                                piece,
                                flags=re.IGNORECASE,
                            )
                            and not self._explicit_algorithms_from_query(piece)
                        ),
                        None,
                    )
                    if aggregation_clause:
                        normalized_subqueries.append(
                            {
                                "id": f"q{aggregation_step}",
                                "query": aggregation_clause,
                                "depends_on": [
                                    item["id"] for item in normalized_subqueries
                                ],
                            }
                        )
                    elif any(
                        term in query.lower()
                        for term in (
                            "compare",
                            "intersection",
                            "共同账户",
                            "交集",
                            "比较",
                            "两份名单",
                            "两份榜单",
                        )
                    ):
                        normalized_subqueries.append(
                            {
                                "id": f"q{aggregation_step}",
                                "query": (
                                    "Compare the preceding algorithm results using only "
                                    "dependency outputs."
                                ),
                                "depends_on": [
                                    item["id"] for item in normalized_subqueries
                                ],
                            }
                        )

                if normalized_subqueries:
                    logger.warning(
                        "⚠️ Normalized schema-invalid planner subqueries (%s) "
                        "using the LLM response or explicit user constraints",
                        type(raw_subqueries).__name__,
                    )
                    subquery_plan["subqueries"] = normalized_subqueries

            plan_items = [
                item
                for item in (subquery_plan.get("subqueries") or [])
                if isinstance(item, dict)
            ]

            assigned_algorithms = set()
            assigned_items = set()

            def restore_branch(item: Dict[str, Any], algorithm_id: str) -> None:
                original_clause = branch_clauses[algorithm_id]
                logger.info(
                    "🔒 Restoring explicit user constraints for %s branch",
                    algorithm_id,
                )
                if "query" in item:
                    item["query"] = original_clause
                else:
                    item["question"] = original_clause
                assigned_algorithms.add(algorithm_id)
                assigned_items.add(id(item))

            # Prefer an algorithm name the planner retained, even if it moved
            # or paraphrased the surrounding scalar parameters.
            for item in plan_items:
                planned_query = str(
                    item.get("query") or item.get("question") or ""
                )
                step_algorithms = self._explicit_algorithms_from_query(
                    planned_query
                )
                if (
                    len(step_algorithms) == 1
                    and step_algorithms[0] in branch_clauses
                    and step_algorithms[0] not in assigned_algorithms
                ):
                    restore_branch(item, step_algorithms[0])

            # If a small model dropped the algorithm labels entirely, align
            # remaining independent execution branches with the user's
            # explicit Step order. Aggregation nodes have two or more parents
            # and are deliberately excluded.
            missing_algorithms = [
                algorithm_id
                for algorithm_id in ordered_algorithms
                if algorithm_id in branch_clauses
                and algorithm_id not in assigned_algorithms
            ]
            unnamed_branches = []
            for item in plan_items:
                if id(item) in assigned_items:
                    continue
                planned_query = str(
                    item.get("query") or item.get("question") or ""
                )
                planned_algorithms = self._explicit_algorithms_from_query(
                    planned_query
                )
                # A small planner can duplicate a requested algorithm across
                # two branches (for example BC + BC instead of BC + PageRank).
                # Once the first occurrence has been assigned, the duplicate
                # is a replaceable branch for whichever explicit algorithm is
                # still missing.  Only protect an item that contains a still
                # unassigned requested algorithm.
                if any(
                    algorithm_id in branch_clauses
                    and algorithm_id not in assigned_algorithms
                    for algorithm_id in planned_algorithms
                ):
                    continue
                dependencies = (
                    item.get("depends_on")
                    or item.get("dependencies")
                    or []
                )
                if len(dependencies) >= 2:
                    continue
                unnamed_branches.append(item)

            if len(unnamed_branches) >= len(missing_algorithms):
                for item, algorithm_id in zip(
                    unnamed_branches,
                    missing_algorithms,
                ):
                    restore_branch(item, algorithm_id)

            # A planner may decompose "compute two top-k rankings and compare"
            # into compute -> extract-top-k for each branch. The extraction
            # questions still contain algorithm names, so the normal selector
            # can execute each graph algorithm a second time and lose hard
            # parameters such as BC k/seed. Top-k is already backend result
            # processing: keep one restored execution branch per explicitly
            # requested algorithm and, when requested, one pure aggregation.
            branch_items = [
                item for item in plan_items if id(item) in assigned_items
            ]
            branch_ids = [
                str(item.get("id"))
                for item in branch_items
                if item.get("id") not in (None, "")
            ]
            if (
                len(branch_clauses) == len(ordered_algorithms)
                and
                len(branch_items) == len(branch_clauses)
                and len(branch_ids) == len(branch_clauses)
            ):
                for item in branch_items:
                    item["depends_on"] = []
                wants_aggregation = any(
                    term in query.lower()
                    for term in (
                        "compare",
                        "intersection",
                        "共同账户",
                        "交集",
                        "比较",
                        "两份名单",
                        "两份榜单",
                        "combine",
                        "combines",
                        "depends on both",
                        "both independent branches",
                    )
                )
                constrained_items = list(branch_items)
                if wants_aggregation:
                    remaining_items = [
                        item
                        for item in plan_items
                        if id(item) not in assigned_items
                    ]
                    aggregation_item = next(
                        (
                            item
                            for item in remaining_items
                            if len(
                                item.get("depends_on")
                                or item.get("dependencies")
                                or []
                            ) >= 2
                        ),
                        None,
                    )
                    if aggregation_item is None:
                        used_ids = {
                            str(item.get("id")) for item in plan_items
                        }
                        aggregation_id = f"q{len(plan_items) + 1}"
                        while aggregation_id in used_ids:
                            aggregation_id += "_aggregation"
                        aggregation_item = {"id": aggregation_id}
                    aggregation_item["query"] = (
                        "Compare the preceding algorithm results using only "
                        "dependency outputs."
                    )
                    aggregation_item["depends_on"] = branch_ids
                    constrained_items.append(aggregation_item)
                if len(plan_items) != len(constrained_items) or any(
                    left is not right
                    for left, right in zip(plan_items, constrained_items)
                ):
                    logger.warning(
                        "⚠️ Pruning %s planner-invented result-processing "
                        "step(s); explicit graph algorithms execute exactly once",
                        len(plan_items) - len(constrained_items),
                    )
                subquery_plan["subqueries"] = constrained_items
                plan_items = constrained_items

            # Preserve an explicitly numbered merge step as well. A planner
            # may replace "intersection" with a different reduction even
            # though both have the same two-parent topology.
            aggregation_step = len(branch_clauses) + 1
            aggregation_clause = next(
                (
                    piece.strip()
                    for piece in re.split(
                        r"(?<=[.!?])\s+|(?=\bStep\s+\d+\b)",
                        query,
                        flags=re.IGNORECASE,
                    )
                    if re.match(
                        rf"\s*Step\s+{aggregation_step}\b",
                        piece,
                        flags=re.IGNORECASE,
                    )
                    and not self._explicit_algorithms_from_query(piece)
                ),
                None,
            )
            if aggregation_clause:
                branch_items = [
                    item for item in plan_items if id(item) in assigned_items
                ]
                branch_ids = [
                    str(item.get("id"))
                    for item in branch_items
                    if item.get("id") not in (None, "")
                ]
                remaining_items = [
                    item for item in plan_items if id(item) not in assigned_items
                ]
                aggregation_item = next(
                    (
                        item
                        for item in remaining_items
                        if len(
                            item.get("depends_on")
                            or item.get("dependencies")
                            or []
                        ) >= 2
                    ),
                    remaining_items[-1] if remaining_items else None,
                )
                if aggregation_item is not None and len(branch_ids) == len(branch_clauses):
                    logger.info(
                        "🔒 Restoring explicit user constraints and dependencies "
                        "for aggregation step"
                    )
                    if "query" in aggregation_item:
                        aggregation_item["query"] = aggregation_clause
                    else:
                        aggregation_item["question"] = aggregation_clause
                    aggregation_item["depends_on"] = branch_ids

                    explicit_step_count = re.search(
                        r"\bexactly\s+(?:a\s+)?"
                        r"(?P<count>\d+|one|two|three|four|five)"
                        r"[-\s]+step\b",
                        query,
                        flags=re.IGNORECASE,
                    )
                    number_words = {
                        "one": 1,
                        "two": 2,
                        "three": 3,
                        "four": 4,
                        "five": 5,
                    }
                    if explicit_step_count:
                        count_token = explicit_step_count.group("count").lower()
                        requested_step_count = number_words.get(
                            count_token,
                            int(count_token) if count_token.isdigit() else 0,
                        )
                        constrained_items = branch_items + [aggregation_item]
                        if (
                            requested_step_count == len(constrained_items)
                            and len(plan_items) > requested_step_count
                        ):
                            logger.warning(
                                "⚠️ Pruning %s planner-invented step(s) to honor "
                                "the explicit exactly-%s-step workflow",
                                len(plan_items) - requested_step_count,
                                requested_step_count,
                            )
                            subquery_plan["subqueries"] = constrained_items
        if (
            len(user_explicit_algorithms) > 1
            and re.search(
                r"\b(no dependenc(?:y|ies)|independent(?:ly)?|in parallel)\b",
                query,
                flags=re.IGNORECASE,
            )
            and isinstance(subquery_plan, dict)
        ):
            for item in subquery_plan.get("subqueries") or []:
                if not isinstance(item, dict):
                    continue
                planned_query = str(item.get("query") or item.get("question") or "")
                step_algorithms = self._explicit_algorithms_from_query(planned_query)
                is_algorithm_execution = bool(
                    re.search(
                        r"\b(run|execute|train|apply|compute)\b",
                        planned_query,
                        flags=re.IGNORECASE,
                    )
                )
                if len(step_algorithms) == 1 and is_algorithm_execution:
                    if item.get("depends_on"):
                        logger.warning(
                            "⚠️ Removing an LLM-invented dependency from explicit "
                            "independent branch %s (%s)",
                            item.get("id"),
                            step_algorithms[0],
                        )
                    item["depends_on"] = []
        if algorithm_constraint:
            planned_queries = []
            if isinstance(subquery_plan, dict):
                for item in subquery_plan.get("subqueries") or []:
                    if isinstance(item, dict):
                        planned_queries.append(str(item.get("query") or item.get("question") or ""))

            constraint_preserved = any(
                self._explicit_algorithm_from_query(planned_query) == algorithm_constraint
                for planned_query in planned_queries
            )
            if not constraint_preserved:
                logger.warning(
                    "⚠️ LLM subquery plan dropped validated algorithm '%s'; "
                    "falling back to a validated one-step DAG",
                    algorithm_constraint,
                )
                subquery_plan = {
                    "subqueries": [{
                        "id": "q1",
                        "query": query_to_use,
                        "depends_on": [],
                    }]
                }
            elif len(planned_queries) > 1 and all(
                self._explicit_algorithm_from_query(planned_query)
                in (None, algorithm_constraint)
                for planned_query in planned_queries
            ):
                logger.info(
                    "🧩 Merging %s '%s' algorithm/post-processing subqueries into "
                    "one algorithm step; ranking/filtering remains post-processing",
                    len(planned_queries),
                    algorithm_constraint,
                )
                subquery_plan = {
                    "subqueries": [{
                        "id": "q1",
                        "query": query_to_use,
                        "depends_on": [],
                    }]
                }
        if callback and isinstance(subquery_plan, dict) and subquery_plan.get("subqueries"):
            callback({
                "type": "result",
                "contentType": "subproblems",
                "content": {"subqueries": subquery_plan.get("subqueries", [])},
            })
        return self.build_dag_from_subquery_plan(subquery_plan)


    async def _select_algorithms_async(
        self,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Resolve deterministic mappings before admitting any LLM work."""
        await call_blocking_async(
            self._find_algorithm,
            respect_preassigned=False,
            callback=callback,
            deterministic_only=True,
        )
        unresolved = any(
            step.task_type is None
            for step in self.dag.steps.values()
        )
        if not unresolved:
            logger.info(
                "✅ Algorithm selection completed deterministically without "
                "entering the shared LLM semaphore"
            )
            return
        await call_reasoner_async(
            self.reasoner,
            self._find_algorithm,
            respect_preassigned=True,
            callback=callback,
            operation_name="find_algorithm",
        )

    def _data_dependency_resolution_requires_reasoner(self) -> bool:
        """Return whether any declared edge still needs semantic inference."""
        return self.dag.data_dependency_requires_reasoner()

    async def _resolve_data_dependencies_async(self) -> None:
        """Keep structurally deterministic dependency work off the LLM lane."""
        if self._data_dependency_resolution_requires_reasoner():
            await call_reasoner_async(
                self.reasoner,
                self.dag.refresh_data_dependency,
                self.reasoner,
                operation_name="refresh_data_dependency",
            )
            return
        await call_blocking_async(self.dag.refresh_data_dependency, self.reasoner)
        logger.info(
            "✅ Data dependencies resolved from explicit DAG structure without "
            "entering the shared LLM semaphore"
        )

    def _find_algorithm(
        self,
        respect_preassigned: bool = False,
        skip_step_ids: Optional[Set[int]] = None,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        deterministic_only: bool = False,
    ):
        """
        Walk the DAG and assign a graph algorithm to each step from its question.

        Args:
            respect_preassigned: Keep expert-assigned algorithms instead of re-matching.
            skip_step_ids: Step IDs to skip algorithm auto-match.
            callback: Optional callback for streaming; each step emits an
                "algorithm_selected" event once its algorithm/task type is resolved.
            deterministic_only: Resolve only explicit algorithms and dependency
                aggregation steps, without invoking the Reasoner.
        """
        skip_step_ids = skip_step_ids or set()
        for step in self.dag.steps.values():
            set_trace_fields(
                step_id=str(step.step_id),
                algorithm=step.graph_algorithm or "unresolved",
            )
            if step.step_id in skip_step_ids:
                logger.warning(
                    "⚠️ Skipping algorithm auto-match (expert mode out-of-bound) | step=%s | question=%s",
                    step.step_id,
                    step.question,
                )
                continue

            if respect_preassigned and step.graph_algorithm:
                if not step.task_type:
                    step.task_type = GraphAnalysisType.GRAPH_ALGORITHM
                logger.info(
                    "✅ Keeping expert-assigned algorithm | step=%s | algorithm=%s",
                    step.step_id,
                    step.graph_algorithm,
                )
                continue

            parent_ids = self.dag.parents_of(step.step_id)
            is_dependency_aggregation = self._is_dependency_aggregation_step(
                step, parent_ids
            )
            explicit_algorithm = (
                None
                if is_dependency_aggregation
                else self._explicit_algorithm_from_query(step.question)
            )
            if is_dependency_aggregation:
                step.task_type = GraphAnalysisType.NUMERIC_ANALYSIS
                step.graph_algorithm = None
                logger.info(
                    "✅ Dependency aggregation selected without redundant LLM "
                    "classification | question: %s",
                    step.question,
                )
                self._emit_algorithm_selected(
                    callback,
                    step,
                    "numeric_analysis",
                    None,
                )
                continue

            if explicit_algorithm:
                selected_task_type_id = self._task_type_for_algorithm(
                    explicit_algorithm
                )
                if not selected_task_type_id:
                    raise RuntimeError(
                        "Validated explicit algorithm is missing its task type: "
                        f"{explicit_algorithm}"
                    )

                # The algorithm identifier has already been validated against
                # the local knowledge base. Asking the LLM to classify the same
                # request and select the same task/algorithm adds three costly
                # inference calls and cannot legitimately override the user's
                # explicit constraint.
                step.task_type = GraphAnalysisType.GRAPH_ALGORITHM
                step.graph_algorithm = explicit_algorithm
                logger.info(
                    "✅ Explicit algorithm selected without redundant LLM calls | "
                    "question: %s, task_type: %s, algorithm: %s",
                    step.question,
                    selected_task_type_id,
                    explicit_algorithm,
                )
                self._emit_algorithm_selected(
                    callback,
                    step,
                    str(selected_task_type_id),
                    explicit_algorithm,
                )
                continue

            if deterministic_only:
                logger.info(
                    "⏭️ Deferring unresolved algorithm selection to the LLM lane | "
                    "step=%s | question=%s",
                    step.step_id,
                    step.question,
                )
                continue

            question_classification = self.reasoner.classify_question_type(step.question)
            logger.info(f"🔍 Question classification: {question_classification}")

            if question_classification is None and explicit_algorithm:
                logger.warning(
                    "⚠️ LLM classification returned None; enforcing validated "
                    "algorithm constraint %s",
                    explicit_algorithm,
                )
                question_classification = {"type": "graph_algorithm"}
            elif question_classification is None:
                error_msg = "Question classification failed: returned None"
                logger.error(f"❌ {error_msg} | question: {step.question}")
                raise RuntimeError(error_msg)
            
            if "error" in question_classification and explicit_algorithm:
                logger.warning(
                    "⚠️ LLM classification failed; enforcing validated algorithm "
                    "constraint %s: %s",
                    explicit_algorithm,
                    question_classification,
                )
                question_classification = {"type": "graph_algorithm"}
            elif "error" in question_classification:
                error_msg = f"Question classification failed: {question_classification.get('error', 'Unknown error')}"
                logger.error(f"❌ {error_msg} | question: {step.question} | details: {question_classification}")
                raise RuntimeError(error_msg)
            
            question_type = question_classification.get("type", "graph_algorithm")
            if is_dependency_aggregation and question_type != "numeric_analysis":
                logger.warning(
                    "⚠️ Downstream result aggregation was classified as %s; "
                    "using numeric_analysis to avoid rerunning graph algorithms",
                    question_type,
                )
                question_type = "numeric_analysis"
            if explicit_algorithm and question_type != "graph_algorithm":
                logger.warning(
                    "⚠️ LLM classified a validated algorithm constraint as %s; "
                    "enforcing graph_algorithm for %s",
                    question_type,
                    explicit_algorithm,
                )
                question_type = "graph_algorithm"
            
            if question_type == "graph_query":
                step.task_type = GraphAnalysisType.GRAPH_QUERY
                step.graph_algorithm = None
                logger.info(f"✅ Classified as graph query | question: {step.question}, task_type: {step.task_type}, reason: {question_classification.get('reason', '')}")
                self._emit_algorithm_selected(callback, step, "graph_query", None)
            elif question_type == "numeric_analysis":
                step.task_type = GraphAnalysisType.NUMERIC_ANALYSIS
                step.graph_algorithm = None
                logger.info(f"✅ Classified as numeric analysis | question: {step.question}, task_type: {step.task_type}, reason: {question_classification.get('reason', '')}")
                self._emit_algorithm_selected(callback, step, "numeric_analysis", None)
            else:
                logger.info(f"📋 Task type selection | question: {step.question}")
                task_type_list = self.expert_search_engine.retrieve_task_type(step.question)
                logger.info(
                    "📋 Retrieved task types: %s",
                    [item.get("id") for item in task_type_list],
                )
                
                task_type_result = self.reasoner.select_task_type(step.question, task_type_list)
                logger.info(f"📋 Task type selection result: {task_type_result}")
                
                if task_type_result is None and explicit_algorithm:
                    selected_task_type_id = self._task_type_for_algorithm(explicit_algorithm)
                    logger.warning(
                        "⚠️ LLM task type selection returned None; using validated task type %s",
                        selected_task_type_id,
                    )
                elif task_type_result is None:
                    error_msg = "Task type selection failed: LLM returned None"
                    logger.error(f"❌ {error_msg} | question: {step.question}")
                    raise RuntimeError(error_msg)
                elif "error" in task_type_result and explicit_algorithm:
                    selected_task_type_id = self._task_type_for_algorithm(explicit_algorithm)
                    logger.warning(
                        "⚠️ LLM task type selection failed; using validated task type %s: %s",
                        selected_task_type_id,
                        task_type_result,
                    )
                elif "error" in task_type_result:
                    error_msg = f"Task type selection failed: {task_type_result.get('error', 'Unknown error')}"
                    logger.error(f"❌ {error_msg} | question: {step.question} | details: {task_type_result}")
                    raise RuntimeError(error_msg)

                else:
                    selected_task_type_id = task_type_result.get("id")

                expected_task_type_id = (
                    self._task_type_for_algorithm(explicit_algorithm)
                    if explicit_algorithm else None
                )
                if explicit_algorithm and selected_task_type_id != expected_task_type_id:
                    logger.warning(
                        "⚠️ LLM selected task type %s for validated algorithm %s; "
                        "using validated task type %s",
                        selected_task_type_id,
                        explicit_algorithm,
                        expected_task_type_id,
                    )
                    selected_task_type_id = expected_task_type_id

                if not selected_task_type_id:
                    error_msg = "Task type selection failed: result missing 'id' field"
                    logger.error(f"❌ {error_msg} | result: {task_type_result}")
                    raise RuntimeError(error_msg)
                
                logger.info(f"🔍 Algorithm selection | task_type: {selected_task_type_id}")
                algorithm_list = self.expert_search_engine.retrieve_algorithm(step.question, selected_task_type_id)
                logger.info(
                    "🔍 Retrieved algorithms: %s",
                    [item.get("id") for item in algorithm_list],
                )
                graph_schema_info = None
                if self.current_graph_dataset:
                    graph_schema_info = {
                        "dataset_name": self.current_dataset_name,
                        "graph_properties": {
                            "directed": self.current_graph_dataset.schema.graph.directed if hasattr(self.current_graph_dataset.schema, 'graph') else True,
                            "heterogeneous": self.current_graph_dataset.schema.graph.heterogeneous if hasattr(self.current_graph_dataset.schema, 'graph') else False,
                            "multigraph": self.current_graph_dataset.schema.graph.multigraph if hasattr(self.current_graph_dataset.schema, 'graph') else False,
                            "weighted": self.current_graph_dataset.schema.graph.weighted if hasattr(self.current_graph_dataset.schema, 'graph') else False,
                        },
                        "vertex_types": [v.type for v in self.current_graph_dataset.schema.vertex] if hasattr(self.current_graph_dataset.schema, 'vertex') else [],
                        "edge_types": [e.type for e in self.current_graph_dataset.schema.edge] if hasattr(self.current_graph_dataset.schema, 'edge') else [],
                        "vertex_configs": [{"type": v.type, "query_field": v.query_field, "attribute_fields": v.attribute_fields}
                                          for v in self.current_graph_dataset.schema.vertex] if hasattr(self.current_graph_dataset.schema, 'vertex') else [],
                        "edge_configs": [{"type": e.type, "source_field": e.source_field, "target_field": e.target_field, "weight_field": e.weight_field}
                                        for e in self.current_graph_dataset.schema.edge] if hasattr(self.current_graph_dataset.schema, 'edge') else [],
                    }
                
                algorithm_result = self.reasoner.select_algorithm(step.question, algorithm_list, graph_schema=graph_schema_info)
                logger.info(f"🔍 Algorithm selection result: {algorithm_result}")
                
                if algorithm_result is None and explicit_algorithm:
                    selected_algorithm_id = explicit_algorithm
                    logger.warning(
                        "⚠️ LLM algorithm selection returned None; enforcing %s",
                        explicit_algorithm,
                    )
                elif algorithm_result is None:
                    error_msg = "Algorithm selection failed: LLM returned None"
                    logger.error(f"❌ {error_msg} | question: {step.question} | task_type: {selected_task_type_id}")
                    raise RuntimeError(error_msg)
                elif "error" in algorithm_result and explicit_algorithm:
                    selected_algorithm_id = explicit_algorithm
                    logger.warning(
                        "⚠️ LLM algorithm selection failed; enforcing %s: %s",
                        explicit_algorithm,
                        algorithm_result,
                    )
                elif "error" in algorithm_result:
                    error_msg = f"Algorithm selection failed: {algorithm_result.get('error', 'Unknown error')}"
                    logger.error(f"❌ {error_msg} | question: {step.question} | task_type: {selected_task_type_id} | details: {algorithm_result}")
                    raise RuntimeError(error_msg)

                else:
                    selected_algorithm_id = algorithm_result.get("id")

                if explicit_algorithm and selected_algorithm_id != explicit_algorithm:
                    logger.warning(
                        "⚠️ LLM selected algorithm %s, but the validated constraint "
                        "requires %s; enforcing the validated constraint",
                        selected_algorithm_id,
                        explicit_algorithm,
                    )
                    selected_algorithm_id = explicit_algorithm

                if not selected_algorithm_id:
                    error_msg = "Algorithm selection failed: result missing 'id' field"
                    logger.error(f"❌ {error_msg} | result: {algorithm_result}")
                    raise RuntimeError(error_msg)
                
                step.task_type = GraphAnalysisType.GRAPH_ALGORITHM
                step.graph_algorithm = selected_algorithm_id
                logger.info(f"✅ Algorithm selected | question: {step.question}, task_type: {selected_task_type_id}, algorithm: {step.graph_algorithm}")
                self._emit_algorithm_selected(callback, step, str(selected_task_type_id), selected_algorithm_id)

    def _emit_algorithm_selected(
        self,
        callback: Optional[Callable[[Dict[str, Any]], None]],
        step: WorkflowStep,
        task_type: str,
        algorithm: Optional[str],
    ):
        """流式下发单个 step 的算法选择结果（algorithm_selected 事件）。"""
        if not callback:
            return
        callback({
            "type": "result",
            "contentType": "algorithm_selected",
            "content": {
                "step_id": int(step.step_id),
                "question": step.question,
                "task_type": task_type,
                "algorithm": algorithm,
            },
        })

    async def _run_algorithm_pipeline(self):
        analysis_result = ""

        for step_id in self.dag.topological_order(): 
            step = self.dag.steps[step_id]

            if not step.graph_algorithm:
                self.dag.set_failed(step_id, "No graph algorithm selected for this step")
                raise RuntimeError(f"Step {step_id} missing graph_algorithm")

            tool_description,  tool_metadata = await self.computing_engine.get_algorithm_description(
                step.graph_algorithm
            )

            logger.info(f"tool_description:{tool_description}")

            extraction_result = await call_reasoner_async(
                self.reasoner,
                self.reasoner.extract_parameters_with_postprocess,
                question=step.question,
                tool_description=tool_description,
                operation_name="extract_parameters_with_postprocess",
            )
            
            logger.info(
                f"✅ LLM extracted parameters: {json.dumps(extraction_result.get('parameters'), ensure_ascii=False)}")

            if extraction_result.get("post_processing_code"):
                logger.info(
                    f"✅ Post-processing code:\n{extraction_result.get('post_processing_code','')}...")

            tool_result = await self.computing_engine.run_algorithm(
                step.graph_algorithm,
                extraction_result.get("parameters", {}),
                extraction_result.get("post_processing_code", "")
            )

            logger.info(f"✅ Tool execution: {tool_result.get('summary','done')}")

            if not tool_result.get("success", False):
                error_msg = tool_result.get("error", "Algorithm execution failed")
                self.dag.set_failed(step_id, error_msg)
                raise RuntimeError(f"Step {step_id} execution failed: {error_msg}")

            llm_analysis = await call_reasoner_async(
                self.reasoner,
                self.reasoner.generate_answer_from_algorithm_result,
                question=step.question,
                tool_description=tool_description,
                tool_result=tool_result,
                operation_name="generate_answer_from_algorithm_result",
            )

            analysis_result += llm_analysis

            self.dag.set_success(
                step_id,
                output_data = None,
                llm_analysis= llm_analysis
            )

        return analysis_result
    

    def _fail_step(self, step_id: int, error_msg: str) -> None:
        """Mark the step as failed and notify the on_step_end hook (if registered)."""
        self.dag.set_failed(step_id, error_msg)
        log_stage_event(
            logger,
            "error",
            "dag.step",
            step_id=str(step_id),
            status="failed",
            error=error_msg,
        )
        if self.on_step_end:
            self.on_step_end(self.dag.steps[step_id])

    async def _run_algorithm_pipeline2(
        self,
        global_round: int = 0,
        *,
        step_ids: Optional[List[int]] = None,
        finalize: bool = True,
    ):
        max_global_rounds = 3
        analysis_blocks: Dict[str, Dict[str, Any]] = {}

        logger.info(f"🧩 _run_algorithm_pipeline2 global_round={global_round}/{max_global_rounds}")

        if step_ids is None and getattr(self, "dag_max_concurrency", 1) > 1:
            return await self._run_algorithm_pipeline_parallel(global_round=global_round)

        execution_order = step_ids if step_ids is not None else self.dag.topological_order()
        for step_id in execution_order:
            step = self.dag.steps[step_id]
            set_trace_fields(
                step_id=str(step_id),
                algorithm=step.graph_algorithm or "unresolved",
            )
            started_ns = time.time_ns()
            ready_ns = getattr(self, "_step_ready_ns", {}).get(step_id, started_ns)
            log_stage_event(
                logger,
                "start",
                "dag.step",
                step_id=str(step_id),
                algorithm=step.graph_algorithm or "unresolved",
                ready_timestamp_ns=ready_ns,
                ready_to_start_s=max(0, started_ns - ready_ns) / 1e9,
                predecessors=list(self.dag.parents_of(step_id)),
            )
            self.dag.set_running(step_id)
            if self.on_step_start:
                self.on_step_start(step)

            tool_description = None
            tool_metadata = None
            tool_result = None

            data_dependency_parents = [self.dag.steps[pid] for pid in self.dag.parents_of(step_id)]
            is_dependency_aggregation = (
                step.task_type == GraphAnalysisType.NUMERIC_ANALYSIS
                and self._is_dependency_aggregation_step(
                    step,
                    [parent.step_id for parent in data_dependency_parents],
                )
            )
            data_dependency_context = {
                "graph_dependencies": [],
                "parameter_dependencies": [],
                "graph_input_adapter_result": None,
                "parameter_input_adapter_result": None,
            }
            
            if data_dependency_parents and not is_dependency_aggregation:
                data_dependency_context = await self.data_dependency_resolver.resolve_dependencies(
                    step_id=step_id,
                    step=step,
                    alg_des_info=tool_metadata,
                    data_dependency_parents=data_dependency_parents
                )
                logger.info(
                    "📊 Dependency context | graph deps: %s | param deps: %s",
                    len(data_dependency_context.get("graph_dependencies", [])),
                    len(data_dependency_context.get("parameter_dependencies", [])),
                )
            elif is_dependency_aggregation:
                logger.info(
                    "⏭️ Skipping LLM dependency analysis for deterministic "
                    "aggregation step %s; all parent outputs are injected below",
                    step_id,
                )
                

            if step.task_type == GraphAnalysisType.GRAPH_ALGORITHM:
                if not step.graph_algorithm:
                    self._fail_step(step_id, "No graph algorithm selected for this step")
                    logger.error(f"❌ Step {step_id} missing graph_algorithm, skipping")
                    continue

                tool_description,  tool_metadata = await self.computing_engine.get_algorithm_description(
                    step.graph_algorithm
                )
                
                if tool_metadata is None:
                    error_msg = f"Cannot get algorithm description for '{step.graph_algorithm}'"
                    logger.error(f"❌ {error_msg}")
                    self._fail_step(step_id, error_msg)
                    continue
                
                logger.info(
                    "🧰 Tool resolved: %s (engine=%s)",
                    tool_metadata.get("name"),
                    tool_metadata.get("engine"),
                )

                try:
                    await self._prepare_graph_for_execution(
                        graph_dependencies=data_dependency_context.get("graph_dependencies") or [],
                        graph_adapter_result=data_dependency_context.get("graph_input_adapter_result"),
                        engine_name=tool_metadata.get("engine"),
                    )
                except Exception as graph_err:
                    self._fail_step(step_id, f"Failed to initialize working graph: {graph_err}")
                    logger.error(f"❌ Step {step_id} graph init failed: {graph_err}, skipping")
                    continue

                # extraction_result = self._prepare_parameters_for_execution(
                #     step=step,
                #     tool_description=tool_description,
                #     vertex_schema=self.global_graph.get_vertex_properties_schema(),
                #     edge_schema=self.global_graph.get_edge_properties_schema(),
                #     dependency_parameters=data_dependency_context.get("parameter_input_adapter_result") or {},
                # )
                
                # if extraction_result is None:
                #     error_msg = "Parameter extraction returned None"
                #     logger.error(f"❌ {error_msg}")
                #     self.dag.set_failed(step_id, error_msg)
                #     raise ValueError(error_msg)

                # logger.info(
                #     "✅ LLM/dependency extracted params: %s",
                #     json.dumps(extraction_result.get("parameters", {}), ensure_ascii=False)
                # )

                # post_processing_info = extraction_result.get("post_processing_code") or {}  
                # is_has_extract_code = bool(post_processing_info.get("is_calculate"))
                # output_schema = post_processing_info.get("output_schema") or {}

                # if post_processing_info.get("code"):
                #     logger.info(
                #         f"✅ Post-processing code:\n{post_processing_info.get('code','')}...")
        
                # tool_result = await self.computing_engine.run_algorithm(
                #     step.graph_algorithm,
                #     extraction_result.get("parameters", {}),
                #     post_processing_info.get("code"),
                #     global_graph=self.global_graph
                # )
                
                # if tool_result is None:
                #     error_msg = "Algorithm execution returned None"
                #     logger.error(f"❌ {error_msg}")
                #     self.dag.set_failed(step_id, error_msg)
                #     raise ValueError(error_msg)
                
                # # Check nested result.error
                # result_data = tool_result.get("result")
                # if result_data is not None and isinstance(result_data, dict) and "error" in result_data:
                #     error_msg = result_data.get("error")
                #     logger.error(f"❌ {error_msg}")
                #     self.dag.set_failed(step_id, error_msg)
                #     raise RuntimeError(error_msg)
                
                # if not tool_result.get("success", False):
                #     error_msg = tool_result.get("error", "Algorithm execution failed")
                #     logger.error(f"❌ {error_msg}")
                #     self.dag.set_failed(step_id, error_msg)
                #     raise RuntimeError(error_msg)
                async def op_prepare_params_and_execute(error_history):
                    extraction_result = await call_reasoner_async(
                        self.reasoner,
                        self._prepare_parameters_for_execution,
                        step=step,
                        tool_description=tool_description,
                        vertex_schema=self.global_graph.get_vertex_properties_schema(),
                        edge_schema=self.global_graph.get_edge_properties_schema(),
                        dependency_parameters=data_dependency_context.get("parameter_input_adapter_result") or {},
                        error_history=error_history,
                        operation_name="prepare_parameters_for_execution",
                    )

                    if extraction_result is None:
                        raise ValueError("Parameter adaptation and post-processing code generation failed, returning an empty result.")

                    execution_parameters = (
                        self._parameters_with_backend_result_requirement(
                            extraction_result.get("parameters", {}),
                            extraction_result.get("post_processing_code") or {},
                        )
                    )
                    tool_result = await self.computing_engine.run_algorithm(
                        step.graph_algorithm,
                        execution_parameters,
                        None,
                        global_graph=self.global_graph
                    )

                    if tool_result is None:
                        raise ValueError("Algorithm execution returned None")
                    logger.info(
                        "📥 Tool response received | algorithm=%s | success=%s",
                        tool_result.get("algorithm"),
                        tool_result.get("success"),
                    )

                    result_data = tool_result.get("result")
                    if isinstance(result_data, dict) and "error" in result_data:
                        raise RuntimeError(result_data.get("error") or "Algorithm execution failed")
                    logger.info(
                        "📦 Tool result payload | type=%s | size=%s",
                        type(result_data).__name__,
                        len(result_data) if hasattr(result_data, "__len__") else "n/a",
                    )


                    if not tool_result.get("success", False):
                        error_msg = tool_result.get("error") or "Algorithm execution failed"
                        logger.info(f"tool_result:{error_msg}")
                        raise RuntimeError(error_msg)

                    return extraction_result, tool_result

                try:
                    extraction_result, raw_tool_result = await self.error_recovery.run(
                        op_prepare_params_and_execute,
                        name=f"prepare_params+execute(step={step_id})",
                        operation_type="generic",
                        location=f"step_{step_id}"
                    )
                except Exception as e:
                    self._fail_step(step_id, str(e))
                    logger.error(f"❌ Step {step_id} algorithm execution failed: {e}, skipping")
                    continue

                initial_post_processing_info = extraction_result.get("post_processing_code") or {}

                async def op_postprocess_only(error_history):
                    postprocess_extraction = extraction_result
                    if error_history:
                        postprocess_extraction = await call_reasoner_async(
                            self.reasoner,
                            self._prepare_parameters_for_execution,
                            step=step,
                            tool_description=tool_description,
                            vertex_schema=self.global_graph.get_vertex_properties_schema(),
                            edge_schema=self.global_graph.get_edge_properties_schema(),
                            dependency_parameters=data_dependency_context.get("parameter_input_adapter_result") or {},
                            error_history=error_history,
                            operation_name="regenerate_post_processing",
                        )
                        if postprocess_extraction is None:
                            raise ValueError("Post-processing code regeneration failed")

                    post_processing_info = (
                        postprocess_extraction.get("post_processing_code") or {}
                    )
                    post_processing_code = post_processing_info.get("code") or ""
                    logger.info(
                        "✅ Generated post-processing code: %s",
                        post_processing_code or "<none; raw algorithm result retained>",
                    )

                    self._validate_post_processing_code(
                        post_processing_code,
                        step.graph_algorithm,
                    )

                    processed_tool_result = self.computing_engine.apply_post_processing(
                        raw_tool_result,
                        post_processing_code,
                        global_graph=self.global_graph,
                    )
                    if not processed_tool_result.get("success", False):
                        raise RuntimeError(
                            processed_tool_result.get("error")
                            or "Post-processing code execution failed"
                        )

                    return post_processing_info, processed_tool_result

                try:
                    if initial_post_processing_info.get("code"):
                        post_processing_info, tool_result = await self.error_recovery.run(
                            op_postprocess_only,
                            name=f"postprocess(step={step_id})",
                            operation_type="generic",
                            location=f"step_{step_id}",
                        )
                    else:
                        post_processing_info = initial_post_processing_info
                        tool_result = raw_tool_result
                        logger.info(
                            "ℹ️ No post-processing requested; retaining raw algorithm result"
                        )
                except Exception as e:
                    self._fail_step(step_id, str(e))
                    logger.error(f"❌ Step {step_id} post-processing failed: {e}, skipping")
                    continue

                is_has_extract_code = bool(post_processing_info.get("is_calculate"))
                output_schema = post_processing_info.get("output_schema") or {}
                if not post_processing_info.get("code"):
                    raw_output_schema = tool_metadata.get("output_params") or {}
                    output_schema = {
                        "description": raw_output_schema.get(
                            "description",
                            f"Raw output from {tool_metadata.get('name', step.graph_algorithm)}",
                        ),
                        "type": "dict",
                        "fields": {
                            "original_result": {
                                "type": raw_output_schema.get("type", "any"),
                                "field_description": raw_output_schema.get(
                                    "description",
                                    "Raw graph algorithm output",
                                ),
                }
            },
        }

                step.add_algorithm_result(
                    tool_name=tool_metadata.get("name", ""),
                    tool_result_data=tool_result.get("result", {}),
                    output_schema=output_schema,
                    is_has_extract_code=is_has_extract_code
                )
                logger.info(f"✅ Tool execution: {tool_result.get('summary','done')}")

                self.dag.set_success(step_id)
                if self.on_step_end:
                    self.on_step_end(step)

            elif step.task_type == GraphAnalysisType.NUMERIC_ANALYSIS:
                logger.info("🧮 Task type: Numeric Analysis")
                
                graph_deps = data_dependency_context.get("graph_dependencies", [])
                param_deps = data_dependency_context.get("parameter_dependencies", [])
                if (
                    data_dependency_parents
                    and not graph_deps
                    and not param_deps
                    and not is_dependency_aggregation
                ):
                    dep_empty_reason = "Dependency resolution returned empty graph/parameter dependencies"
                    logger.error(f"❌ Step {step_id} numeric analysis: {dep_empty_reason}")
                    self._fail_step(step_id, dep_empty_reason)
                    if self.error_recovery and global_round < max_global_rounds:
                        self.error_recovery.global_recover(
                            self.dag,
                            step_id,
                            {"error_type": "DEPENDENCY_EMPTY", "stage": "dependency_resolve"},
                            context={"dependency_parents": [p.step_id for p in data_dependency_parents]},
                            reason="numeric_analysis_dependency_empty",
                        )
                        return await self._run_algorithm_pipeline2(global_round=global_round + 1)
                    continue
                
                dependency_items = []
                execution_data = {}
                tool_description = (
                    "##This step is a numeric analysis task executed by a generated Python function.\n\n"
                    "Inputs are dependency fields extracted from the workflow context.\n"
                )
                for dep_item in graph_deps + param_deps:
                    value = take_sample(dep_item.value)
                    # Sampling is for the LLM prompt only. Numeric code must
                    # receive the complete upstream value or reductions and
                    # intersections silently produce incorrect results.
                    execution_data[dep_item.field_key] = dep_item.value
                    dependency_items.append({
                        "field_key": dep_item.field_key,
                        "field_type": str(dep_item.field_type) if dep_item.field_type else "unknown",
                        "field_desc": dep_item.field_desc,
                        "value": value
                    })
                    tool_description += (
                        f"- `{dep_item.field_key}`: {dep_item.field_desc or ''} "
                        f"(type: {str(dep_item.field_type) if dep_item.field_type else 'unknown'})\n"
                    )

                # A merge node must see every upstream result even if the LLM
                # dependency selector omitted a field. Keep both namespaced and
                # first-seen aliases for backwards compatibility with the
                # PageRank+GCN aggregation path.
                if is_dependency_aggregation:
                    for parent in data_dependency_parents:
                        for output_item in (parent.result or {}).values():
                            for field_key, field_value in (
                                output_item.value or {}
                            ).items():
                                execution_data[
                                    f"step_{parent.step_id}_{field_key}"
                                ] = field_value
                                execution_data.setdefault(field_key, field_value)
                
            
                vertex_schema = {}
                edge_schema = {}
                if self.global_graph:
                    vertex_schema = self.global_graph.get_vertex_properties_schema()
                    edge_schema = self.global_graph.get_edge_properties_schema()
                
                async def op_generate_and_execute_numeric_analysis(error_history):
                    deterministic_result = self._deterministic_dependency_aggregation(
                        step.question,
                        execution_data,
                    )
                    if deterministic_result is not None:
                        logger.info(
                            "✅ Using deterministic dependency aggregation for step %s",
                            step_id,
                        )
                        return deterministic_result

                    code_result = await call_reasoner_async(
                        self.reasoner,
                        self.reasoner.generate_numeric_analysis_code,
                        question=step.question,
                        dependency_items=dependency_items,
                        vertex_schema=vertex_schema,
                        edge_schema=edge_schema,
                        operation_name="generate_numeric_analysis_code",
                    )
                    if code_result is None:
                        raise ValueError("Numeric analysis code generation returned None")

                    numeric_analysis_code = code_result.get("numeric_analysis_code", {})
                    generated_code = numeric_analysis_code.get("code", "")
                    output_schema = numeric_analysis_code.get("output_schema", {})
                    if not generated_code or not generated_code.strip():
                        raise ValueError("Generated numeric analysis code is empty")

                    logger.info(f"✅ Generated numeric analysis code: {generated_code}")
                    code_result_value = self.computing_engine.execute_code(
                        code=generated_code,
                        data=execution_data,
                        global_graph=self.global_graph,
                        is_numeric_analysis=True
                    )

                    if not isinstance(code_result_value, dict):
                        raise RuntimeError("Numeric analysis executor returned non-dict result")

                    if code_result_value.get("error") or code_result_value.get("result").get("error"):
                        raise RuntimeError(code_result_value.get("error") or "Numeric analysis execution failed")

                    return output_schema, code_result_value

                try:
                    output_schema, code_result_value = await self.error_recovery.run(
                        op_generate_and_execute_numeric_analysis,
                        name=f"generate_numeric_code+execute(step={step_id})",
                        operation_type="generic",
                        location=f"step_{step_id}"
                    )
                except Exception as e:
                    self._fail_step(step_id, str(e))
                    logger.error(f"❌ Step {step_id} numeric analysis failed: {e}, skipping")
                    continue

                result = code_result_value.get("result")
                logger.info(f"result:{result}")
                step.add_output(
                    task_type=GraphAnalysisSubType.NUMERIC_COMPUTATION,
                    source="numeric analysis code",
                    output_schema=OutputSchema(
                        description=output_schema.get("description", ""),
                        type=output_schema.get("type", "dict"),
                        fields={
                            name: OutputField(
                                type=info.get("type", ""),
                                field_description=info.get("field_description", "")
                            )
                            for name, info in output_schema.get("fields", {}).items()
                        }
                    ) if output_schema else None,
                    value = result if isinstance(result, dict) else {"result": result},
                    path=None,
                    validate_schema=True
                )

                tool_description += "\nExpected output:\n"
                if output_schema:
                    output_fields = output_schema.get("fields", {}) or {}
                    if output_fields:
                        for name, info in output_fields.items():
                            tool_description += (
                                f"- `{name}`: {info.get('field_description', '')} "
                                f"(type: {info.get('type', '')})\n"
                            )
                    else:
                        tool_description += f"- Output type: {output_schema.get('type', 'dict')}\n"
                else:
                    tool_description += "- Output: numeric analysis result\n"

                tool_result = code_result_value
                
                logger.info("✅ Numeric analysis completed")
                self.dag.set_success(step_id)
                if self.on_step_end:
                    self.on_step_end(step)

            elif step.task_type == GraphAnalysisType.GRAPH_QUERY:
                logger.info("🔍 Task type: Graph Query")
                try:
                    query_result = self.computing_engine.execute_graph_query(step.question)
                    
                    if query_result.get("success"):
                        step.add_output(
                            task_type=GraphAnalysisSubType.SUBGRAPH_EXTRACTION,
                            source="graph_query",
                            output_schema=OutputSchema(
                                description="Graph query result",
                                type="list",
                                fields={
                                    "results": OutputField(
                                        type="list",
                                        field_description="List of query results"
                                    ),
                                    "count": OutputField(
                                        type="int",
                                        field_description="Result count"
                                    ),
                                    "query_type": OutputField(
                                        type="str",
                                        field_description="Query type"
                                    )
                                }
                            ),
                            value={
                                "results": query_result.get("results", []),
                                "count": query_result.get("count", 0),
                                "query_type": query_result.get("query_type", "unknown")
                            },
                            path=None,
                            validate_schema=False
                        )
                        logger.info(f"✅ Graph query done; returned {query_result.get('count', 0)} results")
                        self.dag.set_success(step_id)
                        if self.on_step_end:
                            self.on_step_end(step)
                        
                        tool_result = {
                            "success": True,
                            "result": query_result.get("results", []),
                            "summary": f"Graph query succeeded; returned {query_result.get('count', 0)} results"
                        }
                    else:
                        error_msg = query_result.get("error", "Graph query failed")
                        logger.error(f"❌ Step {step_id} graph query failed: {error_msg}, skipping")
                        self._fail_step(step_id, error_msg)
                        continue
                        
                except Exception as query_err:
                    error_msg = f"Graph query execution failed: {query_err}"
                    logger.error(error_msg, exc_info=True)
                    self._fail_step(step_id, error_msg)
                    continue

            if tool_result is not None:
                report_tool_result = dict(tool_result)
                report_tool_result["result"] = self._compact_result_for_final_report(
                    tool_result.get("result")
                )

                analysis_blocks[str(step_id)] = {
                    "question": step.question,
                    "tool_description": tool_description,
                    "tool_result": report_tool_result,
                }
            log_stage_event(
                logger,
                "end",
                "dag.step",
                step_id=str(step_id),
                algorithm=step.graph_algorithm or "unresolved",
                status=step.status,
            )
            #     try:
            #         llm_analysis = self.reasoner.generate_answer_from_algorithm_result(
            #             question=step.question,
            #             tool_description=tool_description,
            #             tool_result=tool_result,
            #         )
            #         analysis_blocks.append(llm_analysis)
            #         analysis_result += llm_analysis
            #     except Exception as analysis_err:
            #         logger.error(f"❌ Step {step_id} LLM analysis generation failed: {analysis_err}, skipping")
            # else:
            #     logger.warning(f"⚠️ Step {step_id} skipped (no result), excluded from final report")
        
        if not finalize:
            return analysis_blocks

        return await self._finalize_algorithm_pipeline(analysis_blocks)

    async def _run_algorithm_pipeline_parallel(self, global_round: int = 0):
        """Execute dependency-ready DAG steps in bounded parallel waves."""
        analysis_blocks: Dict[str, Dict[str, Any]] = {}
        concurrency = max(1, int(self.dag_max_concurrency))
        if not hasattr(self, "_step_ready_ns"):
            self._step_ready_ns = {}

        while True:
            pending = [
                step_id
                for step_id, step in self.dag.steps.items()
                if step.status == "pending"
            ]
            if not pending:
                break

            ready = self.dag.ready_steps()
            if not ready:
                # The finalizer below reports failed/running/pending nodes with
                # their concrete status.  Avoid spinning when a parent failed.
                break

            for step_id in ready:
                if step_id not in self._step_ready_ns:
                    ready_ns = time.time_ns()
                    self._step_ready_ns[step_id] = ready_ns
                    log_stage_event(
                        logger,
                        "ready",
                        "dag.step",
                        step_id=str(step_id),
                        algorithm=(
                            self.dag.steps[step_id].graph_algorithm or "unresolved"
                        ),
                        ready_timestamp_ns=ready_ns,
                        predecessors=list(self.dag.parents_of(step_id)),
                    )

            for offset in range(0, len(ready), concurrency):
                batch = ready[offset : offset + concurrency]
                logger.info(
                    "⚡ Executing ready DAG batch | steps=%s | concurrency=%s",
                    batch,
                    concurrency,
                )
                results = await asyncio.gather(
                    *(
                        self._run_algorithm_pipeline2(
                            global_round=global_round,
                            step_ids=[step_id],
                            finalize=False,
                        )
                        for step_id in batch
                    ),
                    return_exceptions=True,
                )
                for step_id, result in zip(batch, results):
                    if isinstance(result, BaseException):
                        step = self.dag.steps[step_id]
                        if step.status in {"pending", "running"}:
                            self._fail_step(step_id, str(result))
                        logger.error(
                            "❌ Concurrent DAG step %s failed unexpectedly: %s",
                            step_id,
                            result,
                        )
                        continue
                    analysis_blocks.update(result)

        return await self._finalize_algorithm_pipeline(analysis_blocks)

    async def _finalize_algorithm_pipeline(
        self,
        analysis_blocks: Dict[str, Dict[str, Any]],
    ) -> str:
        """Validate the completed DAG and generate one final report."""
        failed_steps = [
            step for step in self.dag.steps.values()
            if step.status != "success"
        ]
        if failed_steps:
            failure_summary = "; ".join(
                f"step {step.step_id} ({step.status}): {step.error or 'no result'}"
                for step in failed_steps
            )
            raise RuntimeError(f"Workflow execution failed: {failure_summary}")
        if not analysis_blocks:
            raise RuntimeError("Workflow execution produced no successful tool results")

        deterministic_report = self._deterministic_ranking_report(analysis_blocks)
        if deterministic_report is not None:
            logger.info(
                "✅ Rendered deterministic ranking report without entering the LLM queue"
            )
            return deterministic_report

        final_question = (
            "You will be given a mapping of step_id to each step's tool execution output. "
            "Please reorganize all available step results into a single, clear and well-structured "
            "Markdown report for the end user. Use only values present in tool_result; do not "
            "invent nodes, scores, paths, amounts, percentages, or conclusions. Preserve numeric "
            "values exactly. If a requested value is absent, explicitly say it is unavailable."
        )
        final_tool_description = (
            "tool_result is a dict where each key is a step_id and each value contains: "
            "`question`, `tool_description`, and `tool_result`. Use these to produce the final report."
        )
        set_trace_fields(step_id="final_report", algorithm="none")
        final_report = await call_reasoner_async(
            self.reasoner,
            self.reasoner.generate_answer_from_algorithm_result,
            question=final_question,
            tool_description=final_tool_description,
            tool_result=analysis_blocks,
            operation_name="generate_final_report",
        )
        return final_report


    async def _prepare_graph_for_execution(
        self,
        *,
        graph_dependencies: List[Any],
        graph_adapter_result: Optional[Dict[str, Any]],
        engine_name: Optional[str] = None,
    ) -> Tuple[List[VertexData], List[EdgeData]]:
        """
        Initialize the graph to use (full or subgraph) from dependency context.
        """
        if self.global_graph is None:
            raise RuntimeError("Global graph not loaded; cannot run graph algorithms.")

        graph_init_policy = getattr(
            self.computing_engine, "graph_init_policy", "per_step"
        )
        preload_global = graph_init_policy == "preload_global"
        has_graph_dependencies = bool(graph_dependencies)
        if preload_global and has_graph_dependencies and not graph_adapter_result:
            raise RuntimeError(
                "preload-global cannot execute a graph dependency without an "
                "explicit non-empty subgraph adapter result"
            )

        use_subgraph = has_graph_dependencies and bool(graph_adapter_result)
        vertices_to_use = self.global_graph.vertices
        edges_to_use = self.global_graph.edges

        if use_subgraph:
            node_ids_raw = (graph_adapter_result or {}).get("nodes") or []
            edge_pairs_raw = (graph_adapter_result or {}).get("edges") or []
            # Convert to string and remove duplicates while preserving order
            node_ids = list(dict.fromkeys([str(n) for n in node_ids_raw]))
            edge_pairs: List[Tuple[str, str]] = []
            seen_edges = set()
            for edge in edge_pairs_raw:
                if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                    edge_pair = (str(edge[0]), str(edge[1]))
                    if edge_pair not in seen_edges:
                        edge_pairs.append(edge_pair)
                        seen_edges.add(edge_pair)
            if node_ids or edge_pairs:
                vertices_to_use, edges_to_use = reconstruct_graph(
                    node_ids,
                    edge_pairs,
                    self.global_graph.vertices,
                    self.global_graph.edges,
                )
            else:
                if preload_global:
                    raise RuntimeError(
                        "preload-global cannot fall back to the full graph when a "
                        "graph dependency resolves to an empty subgraph"
                    )
                logger.warning("⚠️ Subgraph dependency has no valid nodes/edges; falling back to full graph.")
                use_subgraph = False

        initialize_algorithm = (
            "initialize_graph_pyg" if engine_name == "pyg" else "initialize_graph"
        )
        cache_probe = getattr(
            self.computing_engine, "is_global_graph_initialized", None
        )
        cache_hit = bool(
            not use_subgraph
            and cache_probe is not None
            and cache_probe(initialize_algorithm, self.global_graph)
        )

        payload = None
        if not cache_hit:
            with stage_timer(
                logger,
                "graph.serialize",
                engine=engine_name or "networkx",
                vertex_count=len(vertices_to_use or []),
                edge_count=len(edges_to_use or []),
            ):
                payload = {
                    "vertices": [v.to_dict() for v in vertices_to_use or []],
                    "edges": [e.to_dict() for e in edges_to_use or []],
                }
                if self.current_graph_dataset:
                    payload["dataset_config"] = self.current_graph_dataset.to_dict()

        with stage_timer(
            logger,
            "graph.initialize",
            engine=engine_name or "networkx",
            initialize_algorithm=initialize_algorithm,
            vertex_count=len(vertices_to_use or []),
            edge_count=len(edges_to_use or []),
        ):
            ensure_initialized = getattr(
                self.computing_engine, "ensure_graph_initialized", None
            )
            if ensure_initialized is not None:
                result = await ensure_initialized(
                    initialize_algorithm,
                    payload,
                    global_graph=self.global_graph,
                    is_global_graph=not use_subgraph,
                )
            else:
                # Compatibility for lightweight test doubles and third-party
                # ComputingEngine implementations that predate graph reuse.
                result = await self.computing_engine.run_algorithm(
                    initialize_algorithm,
                    payload,
                )
        if not result.get("success", False):
            raise RuntimeError(result.get("error", "Failed to initialize graph data"))

        logger.info(
            "🗺️ Working graph initialized | engine: %s | use_subgraph: %s | vertices: %s | edges: %s",
            engine_name or "networkx",
            use_subgraph,
            len(vertices_to_use or []),
            len(edges_to_use or []),
        )

        return vertices_to_use, edges_to_use

    def _prepare_parameters_for_execution(
        self,
        *,
        step: WorkflowStep,
        tool_description: Optional[str],
        vertex_schema: Dict[str, str],
        edge_schema: Dict[str, str],
        dependency_parameters: Dict[str, Any],
        error_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Prepare graph algorithm input parameters from data dependencies or LLM output.
        """
        dependency_parameters = dependency_parameters or {}
        trace = {"step_id": getattr(step, "step_id", None), "op": "prepare_params"}

        if (
            step.graph_algorithm == "betweenness_centrality"
            and self._explicit_algorithm_from_query(step.question)
            == "betweenness_centrality"
        ):
            betweenness_parameters = (
                self._validated_explicit_betweenness_parameters(
                    step.question,
                    edge_schema,
                )
            )
            if betweenness_parameters is not None:
                logger.info(
                    "🔒 Validated explicit betweenness parameters | %s",
                    betweenness_parameters,
                )
                return {
                    "parameters": betweenness_parameters,
                    "post_processing_code": (
                        self._deterministic_top_ten_post_processing(step) or {}
                    ),
                    "reasoning": (
                        "Explicit betweenness parameters were parsed and validated "
                        "without LLM parameter guessing."
                    ),
                }

        if (
            step.graph_algorithm == "pagerank"
            and self._explicit_algorithm_from_query(step.question) == "pagerank"
        ):
            pagerank_parameters = self._validated_explicit_pagerank_parameters(
                step.question,
                edge_schema,
            )
            if pagerank_parameters is not None:
                logger.info(
                    "🔒 Validated explicit PageRank parameters | %s",
                    pagerank_parameters,
                )
                return {
                    "parameters": pagerank_parameters,
                    "post_processing_code": (
                        self._deterministic_top_ten_post_processing(step) or {}
                    ),
                    "reasoning": (
                        "Explicit PageRank parameters were parsed and validated "
                        "without LLM parameter guessing."
                    ),
                }

        if (
            step.graph_algorithm
            and step.graph_algorithm.endswith("_node_classification")
            and self._explicit_algorithm_from_query(step.question)
            == step.graph_algorithm
        ):
            question = step.question
            label_match = re.search(
                r"using\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s+as\s+the\s+node\s+label",
                question,
                flags=re.IGNORECASE,
            )
            label_field = label_match.group(1) if label_match else ""
            if label_field not in vertex_schema:
                raise ValueError(
                    "Explicit node-classification request must name a valid vertex "
                    "field using '<field> as the node label'."
                )

            word_numbers = {"one": 1, "two": 2, "three": 3, "four": 4}
            layer_match = re.search(
                r"\b(\d+|one|two|three|four)"
                r"(?:[-\s]+(?:gcn|gat|graphsage))?[-\s]+layers?\b",
                question,
                flags=re.IGNORECASE,
            )
            layer_token = layer_match.group(1).lower() if layer_match else "2"
            num_layers = word_numbers.get(
                layer_token,
                int(layer_token) if layer_token.isdigit() else 2,
            )

            def _number(pattern: str, default: float) -> float:
                match = re.search(pattern, question, flags=re.IGNORECASE)
                return float(match.group(1)) if match else default

            hidden_channels = int(
                _number(r"\b(\d+)\s+hidden\s+channels?\b", 64)
            )
            epochs = int(_number(r"\b(\d+)\s+epochs?\b", 50))
            lr = _number(
                r"learning\s+rate\s+(?:of\s+)?([0-9]*\.?[0-9]+)",
                0.01,
            )
            split_match = re.search(r"\b(\d+)\s*/\s*(\d+)\b", question)
            train_ratio = (
                int(split_match.group(1))
                / (int(split_match.group(1)) + int(split_match.group(2)))
                if split_match
                else 0.8
            )
            device_match = re.search(
                r"\b(cuda(?::\d+)?|cpu)\b", question, re.IGNORECASE
            )
            device = device_match.group(1).lower() if device_match else "auto"

            if min(num_layers, hidden_channels, epochs) < 1:
                raise ValueError(
                    "Explicit node-classification layers, hidden channels, and "
                    "epochs must be positive."
                )
            if lr <= 0:
                raise ValueError(
                    "Explicit node-classification learning rate must be positive."
                )
            if not 0 < train_ratio < 1:
                raise ValueError(
                    "Explicit node-classification train/test split must contain "
                    "positive train and test portions."
                )

            logger.info(
                "🔒 Validated explicit PyG parameters | algorithm=%s label=%s "
                "layers=%s hidden=%s epochs=%s lr=%s train_ratio=%s device=%s",
                step.graph_algorithm,
                label_field,
                num_layers,
                hidden_channels,
                epochs,
                lr,
                train_ratio,
                device,
            )
            return {
                "parameters": {
                    "num_layers": num_layers,
                    "hidden_channels": hidden_channels,
                    "epochs": epochs,
                    "lr": lr,
                    "train_ratio": train_ratio,
                    "node_features": None,
                    "node_labels": None,
                    "node_labels_field": label_field,
                    "device": device,
                },
                "post_processing_code": {
                    "code": (
                        "def process(data):\n"
                        "    suspicious = data.get('suspicious_nodes', [])\n"
                        "    return {\n"
                        "        'original_result': data,\n"
                        "        'test_accuracy': data.get('test_accuracy'),\n"
                        "        'final_loss': data.get('final_loss'),\n"
                        "        'device': data.get('device'),\n"
                        "        'suspicious_node_ids': suspicious,\n"
                        "    }"
                    ),
                    "is_calculate": True,
                    "output_schema": {
                        "description": "Validated GNN classification metrics and node IDs",
                        "type": "dict",
                        "fields": {
                            "original_result": {
                                "type": "dict",
                                "field_description": "Complete node-classification output",
                            },
                            "test_accuracy": {
                                "type": "float",
                                "field_description": "Held-out node classification accuracy",
                            },
                            "final_loss": {
                                "type": "float",
                                "field_description": "Final training loss",
                            },
                            "device": {
                                "type": "str",
                                "field_description": "Actual PyTorch execution device",
                            },
                            "suspicious_node_ids": {
                                "type": "list",
                                "field_description": "Node IDs predicted as a non-zero class",
                            },
                        },
                    },
                },
                "reasoning": (
                    "Explicit PyG parameters validated against the question and "
                    "vertex schema."
                ),
            }

        if dependency_parameters:
            result = self.reasoner.merge_parameters_from_dependencies(
                question=step.question,
                tool_description=tool_description or "",
                vertex_schema=vertex_schema,
                edge_schema=edge_schema,
                dependency_parameters=dependency_parameters,
                error_history=error_history,
                trace=trace,
            )

        else:
            result = self.reasoner.extract_parameters_with_postprocess_new(
                question=step.question,
                tool_description=tool_description or "",
                vertex_schema=vertex_schema,
                edge_schema=edge_schema,
                error_history=error_history,
                trace=trace,
            )

        deterministic_top_ten = self._deterministic_top_ten_post_processing(step)
        if deterministic_top_ten is not None and isinstance(result, dict):
            result["post_processing_code"] = deterministic_top_ten
            result["reasoning"] = (
                "Explicit Top-10 ranking uses validated deterministic "
                "post-processing."
            )
            logger.info(
                "🔒 Using deterministic Top-10 post-processing | algorithm=%s",
                step.graph_algorithm,
            )
        return result
        # result = None
        # try:
        #     if dependency_parameters:
        #         result = self.reasoner.merge_parameters_from_dependencies(
        #             question=step.question,
        #             tool_description=tool_description,
        #             vertex_schema=vertex_schema,
        #             edge_schema=edge_schema,
        #             dependency_parameters=dependency_parameters,
        #             error_history=error_history, 
        #             error_recovery=self.error_recovery
        #         )
        #     else:
        #         result = self.reasoner.extract_parameters_with_postprocess_new(
        #             question=step.question,
        #             tool_description=tool_description,
        #             vertex_schema=vertex_schema,
        #             edge_schema=edge_schema,
        #             error_history=error_history, 
        #             error_recovery=self.error_recovery
        #         )
        # except Exception as e:
        #     logger.info(f"Parameter processing failed: {e}")
        #     result = None

        # return result
    
    def _extract_dag_structure(self) -> Dict[str, Any]:
        """
        Extract subquery structure from the current DAG.

        Returns:
            Dict with a list of subqueries.
        """
        subqueries = []
        for step_id in self.dag.topological_order():
            step = self.dag.steps[step_id]
            
            query_id = None
            for qid, sid in self.query_id_mapping.items():
                if sid == step_id:
                    query_id = qid
                    break
            
            if query_id is None:
                query_id = f"q{step_id}"
            
            depends_on = []
            parent_step_ids = self.dag.parents_of(step_id)
            for dep_step_id in parent_step_ids:
                for qid, sid in self.query_id_mapping.items():
                    if sid == dep_step_id:
                        depends_on.append(qid)
                        break
            
            subqueries.append({
                "id": query_id,
                "query": step.question,
                "depends_on": depends_on,
                "task_type": str(step.task_type) if step.task_type else None,
                "algorithm": step.graph_algorithm
            })
        
        return {"subqueries": subqueries}
    
    def _is_dag_changed(self, old_structure: Dict[str, Any], new_structure: Dict[str, Any]) -> bool:
        """
        Check whether the DAG structure has changed.

        Args:
            old_structure: Previous DAG structure.
            new_structure: New DAG structure.

        Returns:
            True if changed, False otherwise.
        """
        old_queries = old_structure.get("subqueries", [])
        new_queries = new_structure.get("subqueries", [])
        
        if len(old_queries) != len(new_queries):
            return True
        
        for old_q, new_q in zip(old_queries, new_queries):
            if old_q.get("query") != new_q.get("query"):
                return True
            if set(old_q.get("depends_on", [])) != set(new_q.get("depends_on", [])):
                return True
        
        return False
    
    def _refine_dag_with_retry(self, max_retries: int = 1) -> Dict[str, Any]:
        """
        Refine DAG with LLM to clarify task type boundaries.

        Args:
            max_retries: Maximum number of retries.

        Returns:
            Refined DAG info.
        """
        logger.info("🔄 Starting DAG refinement...")
        
        for retry_count in range(max_retries + 1):
            try:
                current_dag_structure = self._extract_dag_structure()
                
                logger.info(f"📋 Current DAG structure (attempt {retry_count + 1}/{max_retries + 1}):")
                logger.info(json.dumps(current_dag_structure, ensure_ascii=False, indent=2))
                
                refined_structure = self.reasoner.refine_subqueries(current_dag_structure)
                
                logger.info("✅ LLM refined DAG:")
                logger.info(json.dumps(refined_structure, ensure_ascii=False, indent=2))
                
                if self._is_dag_changed(current_dag_structure, refined_structure):
                    logger.info("🔄 DAG structure changed; rebuilding...")
                    
                    self.build_dag_from_subquery_plan(refined_structure)
                    self._find_algorithm()
                    
                    logger.info(f"✅ DAG refinement done (iteration {retry_count + 1})")
                else:
                    logger.info("✅ DAG already refined; no further changes")
                    break
                    
            except Exception as e:
                logger.error(f"❌ DAG refinement failed (attempt {retry_count + 1}/{max_retries + 1}): {e}")
                if retry_count == max_retries:
                    logger.warning("⚠️ Max retries reached; continuing with current DAG")
                continue
        
        return self.dag.get_dag_info()

    async def shutdown(self):
        if self.computing_engine:
            await self.computing_engine.shutdown()
        
