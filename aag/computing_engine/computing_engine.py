import asyncio
import importlib
import importlib.util
import yaml
import logging
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional
from aag.utils.path_utils import DEFAULT_CONFIG_SERVER_PATH

from aag.computing_engine.mcp_client import GraphMCPClient
from aag.computing_engine.inprocess_client import InProcessNetworkXClient
from aag.computing_engine.code_executor import DynamicCodeExecutor
from aag.expert_search_engine.database.datatype import GraphData
from aag.computing_engine.graph_query.nl_query_engine import NaturalLanguageQueryEngine, LLMInterface
from aag.computing_engine.graph_query.graph_query import Neo4jGraphClient, Neo4jConfig
from aag.utils.stage_tracing import log_stage_event, stage_timer
from aag.scheduling import get_agentic_scheduler, get_gpu_sharing_coordinator


logger = logging.getLogger(__name__)


class ComputingEngine:
    """
    Unified computing scheduler layer.
    - Manages multiple engines (NetworkX / PyG / Nebula).
    - Exposes a single execution interface to the scheduler.
    - Wraps MCP client communication.
    """

    def __init__(self, config_path: str = DEFAULT_CONFIG_SERVER_PATH):
        self.config_path = Path(config_path)
        self.clients: Dict[str, GraphMCPClient] = {}
        self.engine_supported_algorithms = {}   # algorithm_type -> engine_name
        self.algorithm_tool_mapping = {}        # algorithm_name -> tool_name
        self.parameter_modules = {}
        self._initialized = False
        self.code_executor = DynamicCodeExecutor(timeout=120, auto_install=True)
        self.nl_query_engine: Optional[NaturalLanguageQueryEngine] = None
        self.neo4j_config: Optional[Dict[str, Any]] = None
        self.reasoner = None  # set in initialize_graph_query_engine
        # Graph MCP servers keep one mutable graph per engine process.  The
        # default policy preserves the original per-step initialization
        # semantics.  Benchmarks whose requests all use the same immutable
        # global graph may opt into preload_global to remove repeated payload
        # transfer and graph reconstruction from the request hot path.
        self._graph_init_policy = "per_step"
        self._graph_init_cache_keys: Dict[str, tuple[int, int, int]] = {}
        self._graph_init_cache_refs: Dict[str, GraphData] = {}
        self._graph_init_locks: Dict[str, asyncio.Lock] = {}

    @property
    def graph_init_policy(self) -> str:
        return self._graph_init_policy

    def configure_graph_init_policy(self, policy: str) -> None:
        """Configure graph initialization behavior.

        ``per_step`` is the production-compatible default. ``preload_global``
        is deliberately restricted to the immutable global graph: subgraph
        requests are rejected because both MCP servers currently expose a
        single mutable graph rather than request-scoped graph handles.
        """
        normalized = str(policy or "per_step").strip().lower().replace("-", "_")
        if normalized not in {"per_step", "preload_global"}:
            raise ValueError(
                "graph init policy must be 'per-step' or 'preload-global'"
            )
        if normalized != self._graph_init_policy:
            self._graph_init_cache_keys.clear()
            self._graph_init_cache_refs.clear()
        self._graph_init_policy = normalized

    @staticmethod
    def global_graph_cache_key(graph: GraphData) -> tuple[int, int, int]:
        """Return a process-local identity for one loaded immutable graph.

        Retaining the matching GraphData object in ``_graph_init_cache_refs``
        prevents Python from reusing its id while the MCP cache entry is live.
        """
        return (id(graph), len(graph.vertices or []), len(graph.edges or []))

    @staticmethod
    def _initializer_engine(initialize_algorithm: str) -> str:
        return "pyg" if initialize_algorithm == "initialize_graph_pyg" else "networkx"

    def is_global_graph_initialized(
        self,
        initialize_algorithm: str,
        global_graph: GraphData,
    ) -> bool:
        """Return whether the selected MCP already holds this immutable graph.

        This inexpensive check lets the scheduler avoid serializing the full
        graph before entering :meth:`ensure_graph_initialized`.  The latter
        checks the key again while holding the per-engine lock, so this method
        is only an optimization and never the authority for a cache hit.
        """
        if self._graph_init_policy != "preload_global":
            return False
        engine_name = self._initializer_engine(initialize_algorithm)
        return (
            self._graph_init_cache_keys.get(engine_name)
            == self.global_graph_cache_key(global_graph)
        )

    async def ensure_graph_initialized(
        self,
        initialize_algorithm: str,
        payload: Optional[Dict[str, Any]],
        *,
        global_graph: GraphData,
        is_global_graph: bool,
    ) -> Dict[str, Any]:
        """Initialize an MCP graph or reuse a preloaded immutable global graph.

        A per-engine lock coalesces concurrent cache misses.  This method does
        not attempt to cache subgraphs: the current MCP protocol has no graph
        handle with which to isolate a subgraph from other requests.
        """
        if self._graph_init_policy == "per_step":
            if payload is None:
                raise RuntimeError("per-step graph initialization requires a payload")
            return await self.run_algorithm(initialize_algorithm, payload)

        engine_name = self._initializer_engine(initialize_algorithm)
        if not is_global_graph:
            raise RuntimeError(
                "preload-global graph initialization only supports the immutable "
                "global graph; use --graph-init-policy per-step for subgraph workflows"
            )

        cache_key = self.global_graph_cache_key(global_graph)
        lock = self._graph_init_locks.setdefault(engine_name, asyncio.Lock())
        async with lock:
            cache_hit = self._graph_init_cache_keys.get(engine_name) == cache_key
            log_stage_event(
                logger,
                "metric",
                "graph.initialize_cache",
                engine=engine_name,
                policy="preload_global",
                cache_hit=cache_hit,
                initialization_skipped=cache_hit,
                vertex_count=cache_key[1],
                edge_count=cache_key[2],
            )
            if cache_hit:
                return {
                    "algorithm": initialize_algorithm,
                    "success": True,
                    "cached": True,
                    "summary": f"Reused preloaded global graph for {engine_name}",
                    "engine": engine_name,
                }

            # A caller may omit the expensive full-graph payload only after an
            # optimistic cache check.  If the cache changed in the meantime,
            # fail safely rather than initializing an empty or stale graph.
            if payload is None:
                raise RuntimeError(
                    "preloaded graph cache changed before reuse; retry with a graph payload"
                )

            result = await self.run_algorithm(initialize_algorithm, payload)
            if result.get("success", False):
                self._graph_init_cache_keys[engine_name] = cache_key
                self._graph_init_cache_refs[engine_name] = global_graph
            else:
                self._graph_init_cache_keys.pop(engine_name, None)
                self._graph_init_cache_refs.pop(engine_name, None)
            return result

    async def initialize(self, required_engines: Optional[set[str]] = None):
        """Load config and connect to the requested MCP servers.

        ``None`` preserves the production behavior of starting every configured
        engine.  Benchmarks with a statically known workload may pass an
        allowlist so a CPU-only case does not pay the PyTorch/PyG cold-start
        cost.  This is a startup optimization only; it does not lazy-start an
        engine selected later by an unanticipated request.
        """
        config = self._load_config()
        self.engine_supported_algorithms = config.get("engine_supported_algorithms", {})
        self._parse_algorithm_tool_mapping(config.get("engine_supported_algorithms", {}))

        configured_servers = config.get("servers", {})
        if required_engines is not None:
            required_engines = {str(name).strip() for name in required_engines}
            unknown_engines = required_engines.difference(configured_servers)
            if unknown_engines:
                raise ValueError(
                    "Unknown required computing engines: "
                    + ", ".join(sorted(unknown_engines))
                )
        
        for engine_name, server in configured_servers.items():
            if required_engines is not None and engine_name not in required_engines:
                logger.info(
                    "⏭️ Engine '%s' skipped because this workload does not require it",
                    engine_name,
                )
                continue
            required_modules = server.get("required_modules") or []
            missing_modules = [
                module_name
                for module_name in required_modules
                if importlib.util.find_spec(module_name) is None
            ]
            if missing_modules and server.get("optional", False):
                logger.info(
                    "⏭️ Optional engine '%s' skipped; missing modules: %s",
                    engine_name,
                    ", ".join(missing_modules),
                )
                continue

            if (
                engine_name == "networkx"
                and os.getenv("YIGRAPH_NETWORKX_TRANSPORT", "stdio").strip().lower()
                == "inprocess"
            ):
                client = InProcessNetworkXClient()
            else:
                client = GraphMCPClient(
                    server_command=(sys.executable if server.get("command", "python") == "python" else server["command"]),
                    server_args=server.get("args", [])
                )
            ok = await client.connect()
            if ok:
                self.clients[engine_name] = client
                logger.info(f"✅ Engine '{engine_name}' connected")
            else:
                logger.warning(f"⚠️ Engine '{engine_name}' failed to connect")

            try:
                module_path = f"aag.computing_engine.{engine_name}_server.parameter_utils"
                module = importlib.import_module(module_path)
                self.parameter_modules[engine_name] = module
                logger.info(f"🧩 Loaded parameter module: {module_path}")
            except ImportError as e:
                logger.warning(f"⚠️ No parameter_utils.py found for engine '{engine_name}' ({e})")
        self._initialized = True
        logger.info(f"✅ Loaded {len(self.clients)} computing engines")
        # logger.info(f"🧠 Annotation modules loaded: {list(self.parameter_modules.keys())}")


    def _load_config(self) -> dict:
        """Load engine definitions from config file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _parse_algorithm_tool_mapping(self, engine_algorithms: dict):
        """
        engine_supported_algorithms:
          networkx:
            bfs:
              - tool: bfs_edges
        """
        
        for engine_name, algorithms in engine_algorithms.items():
            engine_mapping = {}
            
            for algo_name, tool_configs in algorithms.items():
                if isinstance(tool_configs, list) and len(tool_configs) > 0:
                    tool_config = tool_configs[0]
                    tool_base_name = tool_config.get("tool")
                    if tool_base_name and isinstance(tool_base_name, str):
                        engine_mapping[algo_name] = f"run_{tool_base_name}"
                    else:
                        logger.warning(f"⚠️ Invalid tool name for algorithm '{algo_name}' in engine '{engine_name}': {tool_base_name}")
            
            self.algorithm_tool_mapping[engine_name] = engine_mapping
        
        logger.info(f"✅ Parsed {sum(len(m) for m in self.algorithm_tool_mapping.values())} algorithm-tool mappings")
        logger.debug(f"Algorithm-tool mapping: {self.algorithm_tool_mapping}")

    def _resolve_engine(self, algo_name: str) -> str:
        """Resolve which engine owns the given algorithm."""
        algo_name = algo_name.lower()
        for engine, algorithms in self.engine_supported_algorithms.items():
            if isinstance(algorithms, dict):
                if algo_name in algorithms:
                    return engine
        logger.warning(f"⚠️ Algorithm '{algo_name}' not found in config; fallback to 'networkx'")
        return "networkx"

    def _resolve_tool_name(self, algo_name: str, engine_name: str) -> str:
        """
        Resolve the actual tool name from algorithm and engine.

        Args:
            algo_name: Algorithm name (e.g. "bfs").
            engine_name: Engine name (e.g. "networkx").

        Returns:
            Tool name (e.g. "run_bfs_edges").

        Raises:
            ValueError: If tool name cannot be resolved.
        """
        engine_mapping = self.algorithm_tool_mapping.get(engine_name, {})
        if algo_name in engine_mapping:
            return engine_mapping[algo_name]
        
        logger.error(f"❌ Cannot resolve tool name for algorithm '{algo_name}' in engine '{engine_name}'")
        raise ValueError(f"Algorithm '{algo_name}' has no tool mapping in engine '{engine_name}'. "
                         f"Please check config_servers.yaml")

    async def run_algorithm(self, algo_name: str, parameters: Dict[str, Any], post_processing_code: Optional[str] = None, global_graph: Optional[GraphData] = None) -> Dict[str, Any]:
        """Run the specified algorithm."""
        decision = None
        decision_finalized = False
        try:
            engine_name = self._resolve_engine(algo_name)
            if engine_name not in self.clients:
                return {"success": False, "error": f"Engine '{engine_name}' not connected"}

            client = self.clients[engine_name]
            tool_name = self._resolve_tool_name(algo_name, engine_name)
            
            # Work on a request-local mapping.  Parameter normalization and the
            # experiment guards below must never mutate a DAG object that can be
            # reused by another request.
            prepared_params = dict(parameters or {})
            if self._should_normalize(engine_name, tool_name):
                prepared_params = self._normalize_parameters(engine_name, tool_name, prepared_params)

            # A frozen experiment may validate the LLM-extracted algorithm
            # parameters at the tool boundary.  This is deliberately opt-in:
            # normal YiGraph requests retain the parameters produced by the
            # planner.  The guard prevents a missing sampled-BC ``k`` from
            # silently becoming an intractable exact million-node workload.
            frozen_parameters_raw = os.getenv(
                f"YIGRAPH_FROZEN_{algo_name.upper()}_PARAMETERS_JSON", ""
            ).strip()
            if frozen_parameters_raw:
                frozen_parameters = json.loads(frozen_parameters_raw)
                if not isinstance(frozen_parameters, dict):
                    raise ValueError(
                        f"frozen parameters for {algo_name} must be a JSON object"
                    )
                for parameter_name, frozen_value in frozen_parameters.items():
                    extracted_value = prepared_params.get(parameter_name)
                    if extracted_value != frozen_value:
                        log_stage_event(
                            logger,
                            "enforce",
                            "compute.parameter_guard",
                            algorithm=algo_name,
                            parameter=parameter_name,
                            extracted_value=extracted_value,
                            frozen_value=frozen_value,
                        )
                    prepared_params[parameter_name] = frozen_value

            fixed_device = os.getenv(
                f"YIGRAPH_FIXED_{algo_name.upper()}_DEVICE", "auto"
            ).strip().lower()
            if fixed_device == "gpu":
                fixed_device = "cuda"
            if fixed_device not in {"auto", "cpu", "cuda"}:
                raise ValueError(
                    f"YIGRAPH_FIXED_{algo_name.upper()}_DEVICE must be auto, cpu, or cuda"
                )
            if fixed_device != "auto":
                extracted_device = prepared_params.get(
                    "yigraph_device", prepared_params.get("device", "auto")
                )
                prepared_params["yigraph_device"] = fixed_device
                log_stage_event(
                    logger,
                    "enforce",
                    "compute.fixed_placement",
                    algorithm=algo_name,
                    extracted_device=extracted_device,
                    selected_device=fixed_device,
                )
            
            logger.info(f"🚀 Running '{algo_name}' (tool: {tool_name}) on engine [{engine_name}]")
            requested_device = prepared_params.get(
                "yigraph_device", prepared_params.get("device", "auto")
            )
            device_scheduler = get_agentic_scheduler()
            decision = await device_scheduler.choose(
                algo_name,
                requested_device,
                reasoner=self.reasoner,
            )
            if engine_name == "networkx" and algo_name in {
                "pagerank", "betweenness_centrality"
            }:
                prepared_params["yigraph_device"] = decision.device
            elif engine_name == "pyg" and decision.source != "capability_default":
                prepared_params["device"] = decision.device

            async def invoke_tool() -> Dict[str, Any]:
                return await client.call_tool(
                    tool_name,
                    prepared_params,
                    post_processing_code,
                    global_graph,
                )

            call_started = time.perf_counter()
            with stage_timer(
                logger,
                "compute.tool_call",
                algorithm=algo_name,
                tool=tool_name,
                engine=engine_name,
                requested_device=requested_device,
                selected_device=decision.device,
                decision_source=decision.source,
            ):
                if decision.device == "cuda":
                    intensity = device_scheduler.gpu_intensity(algo_name)
                    activity_class = (
                        "transfer_intensive"
                        if intensity is None or intensity > 1.0
                        else "device_intensive"
                    )
                    coordinator = get_gpu_sharing_coordinator()
                    async with coordinator.admit(
                        owner="graph_operator",
                        activity_class=activity_class,
                        algorithm=algo_name,
                        intensity=intensity,
                    ):
                        result = await invoke_tool()
                else:
                    result = await invoke_tool()
            call_wall_s = time.perf_counter() - call_started
            if result.get("success", False):
                device_scheduler.observe(
                    algo_name,
                    decision,
                    result,
                    call_wall_s=call_wall_s,
                )
                decision_finalized = True
            else:
                device_scheduler.abandon(
                    algo_name,
                    decision,
                    reason=str(result.get("error") or "tool returned success=false"),
                )
                decision_finalized = True
            result.setdefault("scheduler_selected_device", decision.device)
            result.setdefault("scheduler_decision_source", decision.source)
            result.setdefault("scheduler_decision_reason", decision.reason)
            result.setdefault("scheduler_llm_wall_s", decision.scheduler_llm_wall_s)
            result.setdefault("scheduler_probe_kind", decision.probe_kind)
            return result

        except Exception as e:
            if decision is not None and not decision_finalized:
                device_scheduler.abandon(
                    algo_name,
                    decision,
                    reason=f"exception before observation: {e}",
                )
            logger.error(f"❌ Algorithm '{algo_name}' failed: {e}")
            return {"success": False, "error": str(e)}

    def apply_post_processing(
        self,
        algorithm_result: Dict[str, Any],
        post_processing_code: Optional[str],
        global_graph: Optional[GraphData] = None,
    ) -> Dict[str, Any]:
        """Apply generated code to a completed algorithm result.

        Keeping this operation separate from ``run_algorithm`` allows callers to
        retry faulty generated code without executing the graph algorithm again.
        The input result is copied so a failed post-processing attempt never
        destroys the raw algorithm output needed by a later retry.
        """
        if not post_processing_code:
            return dict(algorithm_result)

        input_payload = algorithm_result.get("result")
        postprocess_started = time.perf_counter()
        processed = self.execute_code(
            post_processing_code,
            input_payload,
            global_graph=global_graph,
            fallback_to_direct_exec=False,
        )
        postprocess_wall_s = time.perf_counter() - postprocess_started
        if not processed.get("success", False):
            return {
                "success": False,
                "error": (
                    "Post-processing code execution failed: "
                    f"{processed.get('error') or 'unknown error'}"
                ),
                "raw_result": dict(algorithm_result),
            }

        result = dict(algorithm_result)
        result["result"] = processed.get("result")
        result["python_postprocess_wall_s"] = round(postprocess_wall_s, 6)
        result["python_postprocess_input_items"] = (
            len(input_payload) if hasattr(input_payload, "__len__") else None
        )
        processed_payload = processed.get("result")
        result["python_postprocess_output_items"] = (
            len(processed_payload) if hasattr(processed_payload, "__len__") else None
        )
        log_stage_event(
            logger,
            "metric",
            "compute.result_postprocess_metrics",
            algorithm=algorithm_result.get("algorithm"),
            python_postprocess_wall_s=result["python_postprocess_wall_s"],
            python_postprocess_input_items=result[
                "python_postprocess_input_items"
            ],
            python_postprocess_output_items=result[
                "python_postprocess_output_items"
            ],
        )
        result["summary"] = (
            f"{algorithm_result.get('summary', '')} "
            "(Local post-processing applied)"
        ).strip()
        return result

    async def get_algorithm_description(self, algo_name: str) -> tuple[str, Optional[dict]]:
        """Get tool description (input/output schema) for the given algorithm."""
        engine = self._resolve_engine(algo_name)
        client = self.clients.get(engine)
        if not client:
            return f"⚠️ Engine '{engine}' not connected.\n", None

        tool_name = self._resolve_tool_name(algo_name, engine)
        tool_info = client.available_tools.get(tool_name)
        if not tool_info:
            return f"⚠️ Tool '{tool_name}' not found in engine '{engine}'.\n", None

        input_schema = tool_info.get("input_schema", {})
        output_schema = tool_info.get("output_schema", {})
        annotated_input = self._annotate_schema(input_schema, engine)
        doc = (
            f"### `{tool_name}` (Engine: {engine})\n"
            f"**Description:** {tool_info.get('description', 'No description')}\n\n"
            f"**Input Parameters** *(with system-injected annotations)*:\n"
            f"```json\n{json.dumps(annotated_input, indent=2, ensure_ascii=False)}\n```\n\n"
            f"**Output Structure** *(data received by your `process(data)` in the `result` field)*:\n"
            f"```json\n{json.dumps(output_schema, indent=2, ensure_ascii=False)}\n```\n"
            f"{'-'*50}\n"
        )

        tool_metadata = {
            "name": tool_name,
            "engine": engine,
            "description": tool_info.get("description", "No description"),
            "input_params": annotated_input,
            "output_params": output_schema,
        }
        logger.debug(f"🧩 Generated description for '{tool_name}':\n{doc}")
        return doc, tool_metadata

    def _annotate_schema(self, input_schema: Dict, engine_name: str) -> Dict:
        """
        Dispatch to each engine's schema annotation; engines define annotate_schema() in their server module.
        """
        module = self.parameter_modules.get(engine_name)
        if not module:
            logger.debug(f"⚠️ No annotation module for engine '{engine_name}'")
            return input_schema

        annotate_func = getattr(module, "annotate_schema", None)

        if callable(annotate_func):
            try:
                return annotate_func(input_schema)
            except Exception as e:
                logger.error(f"❌ Error running annotate_schema() for '{engine_name}': {e}")
        return input_schema
    

    def _should_normalize(self, engine_name: str, tool_name: str) -> bool:
        module = self.parameter_modules.get(engine_name)
        if not module:
            return False
        guard = getattr(module, "should_normalize", None)
        if callable(guard):
            return guard(tool_name)
        return hasattr(module, "normalize_parameters")

    def _normalize_parameters(self, engine_name: str, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        module = self.parameter_modules.get(engine_name)
        if not module:
            return parameters
        normalize_fn = getattr(module, "normalize_parameters", None)
        if not callable(normalize_fn):
            return parameters

        client = self.clients.get(engine_name)
        tool_info = client.available_tools.get(tool_name) if client else None
        try:
            return normalize_fn(tool_name, dict(parameters or {}), tool_info, logger=logger)
        except Exception as exc:
            logger.warning("⚠️ Parameter normalization failed (%s): %s", tool_name, exc)
            return parameters

    def execute_code(self, code: str, data: Any, global_graph: Optional[GraphData] = None, fallback_to_direct_exec: bool = True, is_numeric_analysis: bool = False) -> Any:
        """
        Execute dynamically generated code (numeric analysis, post-processing, etc.).

        Args:
            code: Python code string to execute.
            data: Data passed to the code (dict or other).
            fallback_to_direct_exec: If code is not a process() function, run it directly.
            is_numeric_analysis: If True, unpack as **data; else pass data as-is.

        Returns:
            Execution result.

        Raises:
            RuntimeError: If execution fails.
        """
        try:
            value = self.code_executor.execute(code, data, global_graph=global_graph, is_numeric_analysis=is_numeric_analysis)
            return {
                "algorithm": "numeric_analysis_code",
                "success": True,
                "result": value,
                "error": None,
                "summary": "Numeric analysis code executed successfully.",
        }
        except (ValueError, AttributeError) as e:
            if not fallback_to_direct_exec:
                return {"success": False, "result": None, "error": str(e), "summary": "Numeric analysis code execution failed."}
            try:
                if isinstance(data, dict):
                    namespace = {**data, "__builtins__": __builtins__}
                else:
                    namespace = {"data": data, "__builtins__": __builtins__}
                exec(code, namespace)
                return {
                        "algorithm": "numeric_analysis_code",
                        "success": True,
                        "result": namespace.get("result", data),
                        "error": None,
                        "summary": "Numeric analysis code executed successfully via direct exec fallback.",
                }
            except Exception as fallback_error:
                return {"success": False, "result": None, "error": str(fallback_error), "summary": "Numeric analysis code execution failed."}
        except Exception as e:
            return {"success": False, "result": None, "error": str(e), "summary": "Numeric analysis code execution failed."}

    def initialize_graph_query_engine(self, neo4j_config: Dict[str, Any], reasoner):
        """
        Initialize the graph query engine.

        Args:
            neo4j_config: Neo4j config dict (enabled, uri, user, password).
            reasoner: Reasoner instance for LLM calls.
        """
        try:
            self.neo4j_config = neo4j_config
            self.reasoner = reasoner
            logger.info(f"📝 Initializing graph query engine; config: {neo4j_config}")

            if not neo4j_config.get("enabled", False):
                logger.info("ℹ NaturalLanguageQueryEngine disabled in config")
                self.nl_query_engine = None
                return

            logger.info("📝 Neo4j enabled; creating connection...")
            config = Neo4jConfig(
                uri=neo4j_config.get("uri", "bolt://localhost:7687"),
                user=neo4j_config.get("user", "neo4j"),
                password=neo4j_config.get("password", "")
            )
            logger.info(f"📝 Creating Neo4jGraphClient, uri={config.uri}")
            db_client = Neo4jGraphClient(config)
            logger.info("📝 Creating NaturalLanguageQueryEngine")
            # Wrap reasoner in LLMInterface
            llm_interface = LLMInterface(reasoner)
            self.nl_query_engine = NaturalLanguageQueryEngine(db_client, llm_interface)
            self.nl_query_engine.initialize()
            logger.info("✓ NaturalLanguageQueryEngine initialized in ComputingEngine")
        except Exception as e:
            logger.error(f"✗ NaturalLanguageQueryEngine initialization failed: {e}", exc_info=True)
            self.nl_query_engine = None

    def execute_graph_query(self, query: str) -> Dict[str, Any]:
        """
        Execute a graph query.

        Args:
            query: User query.

        Returns:
            Result dict with success, results, count, query_type, etc.
        """
        if not self.nl_query_engine:
            return {
                "success": False,
                "error": "Graph query engine not initialized; check Neo4j config."
            }
        try:
            result = self.nl_query_engine.ask(query)
            return result
        except Exception as e:
            logger.error(f"Graph query execution failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": f"Graph query execution failed: {str(e)}"
            }

    async def shutdown(self):
        """Disconnect all engines."""
        # MCP stdio contexts are entered sequentially in one task, so unwind
        # them in reverse order just like an AsyncExitStack.
        for name, client in reversed(self.clients.items()):
            await client.disconnect()
        self._graph_init_cache_keys.clear()
        self._graph_init_cache_refs.clear()
        logger.info("👋 All computing engines disconnected")
