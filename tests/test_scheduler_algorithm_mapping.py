"""Regression tests for validated LLM algorithm mappings in the scheduler."""

import asyncio
from types import SimpleNamespace

from aag.engine.scheduler import Scheduler
from aag.models.graph_workflow_dag import GraphWorkflowDAG, WorkflowStep
from aag.models.task_types import GraphAnalysisType
from scripts.workload_benchmark_common import heavy_betweenness_gat_workload


class _RewriteAndDropReasoner:
    def __init__(self):
        self.planned_query = None
        self.classification_calls = 0
        self.task_type_selection_calls = 0
        self.algorithm_selection_calls = 0

    def rewrite_query(self, **_kwargs):
        return {
            "rewritten_query": (
                "Check whether the current transaction graph is a directed "
                "acyclic graph and return the boolean result."
            ),
            "reasoning": "A directed acyclic graph check is required.",
            "mapped_concepts": [
                {
                    "original_concept": "directed-graph acyclicity check",
                    "mapped_to": "is_directed_acyclic_graph",
                }
            ],
        }

    def plan_subqueries(self, _decompose, query):
        self.planned_query = query
        # Simulate a small LLM dropping the algorithm identifier while planning.
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": "Check whether the graph is a DAG.",
                    "depends_on": [],
                }
            ]
        }

    def classify_question_type(self, _question):
        self.classification_calls += 1
        return {"type": "numeric_analysis", "reason": "Conflicting LLM result"}

    def select_task_type(self, _question, _task_types):
        self.task_type_selection_calls += 1
        return {"id": "Centrality"}

    def select_algorithm(self, _question, _algorithms, graph_schema=None):
        self.algorithm_selection_calls += 1
        return {"id": "pagerank"}


class _SplitAlgorithmAndTopKReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": (
                        "Compute betweenness centrality for all account nodes "
                        "using betweenness_centrality."
                    ),
                    "depends_on": [],
                },
                {
                    "id": "q2",
                    "query": "Return the ten accounts with the highest scores.",
                    "depends_on": ["q1"],
                },
            ]
        }


class _HybridDagReasoner:
    def classify_question_type(self, _question):
        return {"type": "graph_algorithm", "reason": "Small-model misclassification"}

    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": "Run pagerank exactly once and return the top ten nodes.",
                    "depends_on": [],
                },
                {
                    "id": "q2",
                    "query": (
                        "Run gcn_node_classification exactly once on cuda:0 using "
                        "prior_sar_count as the node label."
                    ),
                    # Simulate a small model inventing a dependency that
                    # contradicts the user's explicit parallel-branch request.
                    "depends_on": ["q1"],
                },
                {
                    "id": "q3",
                    "query": "Report both results and their node-ID intersection.",
                    "depends_on": ["q1", "q2"],
                },
            ]
        }


class _HeavyHybridDagReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": (
                        "Run betweenness_centrality exactly once with k=512, "
                        "normalized=True, weight=None, endpoints=False, and "
                        "seed=42; retain the ten highest-scoring accounts."
                    ),
                    "depends_on": [],
                },
                {
                    "id": "q2",
                    "query": (
                        "Run gat_node_classification exactly once using "
                        "prior_sar_count as the node label, 3 GAT layers, 128 "
                        "hidden channels, 100 epochs, learning rate 0.005, an "
                        "80/20 split, and device cuda:0."
                    ),
                    # The scheduler must remove this contradiction of the
                    # explicit independent-branch requirement.
                    "depends_on": ["q1"],
                },
                {
                    "id": "q3",
                    "query": (
                        "Report the betweenness top ten, GAT metrics, and their "
                        "node-ID intersection."
                    ),
                    "depends_on": ["q1", "q2"],
                },
            ]
        }


class _DistortedBetweennessPageRankReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": (
                        "Run pagerank with seed=42 and normalized=True; return "
                        "the top ten nodes."
                    ),
                    "depends_on": [],
                },
                {
                    "id": "q2",
                    "query": (
                        "Run out_degree_centrality and keep its ten highest "
                        "account IDs."
                    ),
                    "depends_on": [],
                },
                {
                    "id": "q3",
                    "query": "Run a shortest path operation on the graph.",
                    # Simulate the planner both replacing the requested pure
                    # aggregation and dropping its two dependencies.
                    "depends_on": [],
                },
            ]
        }


class _DuplicateBetweennessReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": "Run betweenness_centrality and return its top ten nodes.",
                    "depends_on": [],
                },
                {
                    "id": "q2",
                    "query": "Run betweenness_centrality again and return its top ten nodes.",
                    "depends_on": [],
                },
                {
                    "id": "q3",
                    "query": "Report both top-ten rankings.",
                    "depends_on": ["q1", "q2"],
                },
            ]
        }


class _ExtraReductionReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {
                    "id": "q1",
                    "query": "Run betweenness_centrality and keep the top ten.",
                    "depends_on": [],
                },
                {
                    "id": "q2",
                    "query": "Run pagerank and keep the top ten.",
                    "depends_on": [],
                },
                {
                    "id": "q3",
                    "query": "Calculate the sum of the PageRank scores.",
                    "depends_on": ["q2"],
                },
                {
                    "id": "q4",
                    "query": "Report both rankings and their intersection.",
                    "depends_on": ["q1", "q2"],
                },
            ]
        }


class _MalformedSubqueriesReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {"subqueries": "The planner emitted prose instead of a step list."}


class _OverdecomposedRankingReasoner:
    def plan_subqueries(self, _decompose, _query):
        return {
            "subqueries": [
                {"id": "q1", "query": "Compute PageRank scores.", "depends_on": []},
                {
                    "id": "q2",
                    "query": "Compute betweenness centrality scores.",
                    "depends_on": [],
                },
                {
                    "id": "q3",
                    "query": "Extract the PageRank top 10.",
                    "depends_on": ["q1"],
                },
                {
                    "id": "q4",
                    "query": "Extract the betweenness centrality top 10.",
                    "depends_on": ["q2"],
                },
                {
                    "id": "q5",
                    "query": "Compare both rankings.",
                    "depends_on": ["q3", "q4"],
                },
            ]
        }


def _scheduler_with_algorithms(*algorithm_ids):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.expert_search_engine = SimpleNamespace(
        algo_index={algorithm_id: {} for algorithm_id in algorithm_ids},
        task_index={
            "Basics": {"algorithm": ["is_directed_acyclic_graph"]},
            "Centrality": {
                "algorithm": ["pagerank", "betweenness_centrality"]
            },
        },
        retrieve_task_type=lambda _question: [{"id": "Centrality"}],
        retrieve_algorithm=lambda _question, _task_type: [
            {"id": "is_directed_acyclic_graph"}
        ],
    )
    scheduler.current_graph_dataset = None
    return scheduler


def test_unique_mapped_algorithm_is_validated():
    scheduler = _scheduler_with_algorithms("is_directed_acyclic_graph")

    result = scheduler._algorithm_from_mapped_concepts(
        [
            {"mapped_to": "not_a_real_algorithm"},
            {"mapped_to": "is_directed_acyclic_graph"},
        ]
    )

    assert result == "is_directed_acyclic_graph"


def test_multiple_mapped_algorithms_are_not_promoted_to_query_constraint():
    scheduler = _scheduler_with_algorithms("pagerank", "betweenness_centrality")

    result = scheduler._algorithm_from_mapped_concepts(
        [
            {"mapped_to": "pagerank"},
            {"mapped_to": "betweenness_centrality"},
        ]
    )

    assert result is None


def test_rewrite_mapping_survives_subquery_planner():
    scheduler = _scheduler_with_algorithms("is_directed_acyclic_graph")
    scheduler.reasoner = _RewriteAndDropReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None

    dag = scheduler._build_dag_from_query(
        "Use a directed-graph acyclicity-checking algorithm on the graph."
    )

    assert "is_directed_acyclic_graph" in scheduler.reasoner.planned_query
    assert len(dag.steps) == 1
    assert "is_directed_acyclic_graph" in dag.steps[1].question


def test_validated_explicit_algorithm_skips_redundant_llm_selection():
    scheduler = _scheduler_with_algorithms(
        "is_directed_acyclic_graph",
        "pagerank",
    )
    scheduler.reasoner = _RewriteAndDropReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None

    dag = scheduler._build_dag_from_query(
        "Use a directed-graph acyclicity-checking algorithm on the graph."
    )
    scheduler._find_algorithm()

    step = dag.steps[1]
    assert scheduler.reasoner.classification_calls == 0
    assert scheduler.reasoner.task_type_selection_calls == 0
    assert scheduler.reasoner.algorithm_selection_calls == 0
    assert step.task_type == GraphAnalysisType.GRAPH_ALGORITHM
    assert step.graph_algorithm == "is_directed_acyclic_graph"


def test_deterministic_algorithm_mapping_bypasses_llm_semaphore(monkeypatch):
    scheduler = _scheduler_with_algorithms("is_directed_acyclic_graph")
    scheduler.reasoner = _RewriteAndDropReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    dag = scheduler._build_dag_from_query(
        "Use a directed-graph acyclicity-checking algorithm on the graph."
    )

    async def fail_if_called(*_args, **_kwargs):
        raise AssertionError("deterministic selection entered the LLM semaphore")

    monkeypatch.setattr("aag.engine.scheduler.call_reasoner_async", fail_if_called)
    asyncio.run(scheduler._select_algorithms_async())

    assert dag.steps[1].graph_algorithm == "is_directed_acyclic_graph"
    assert scheduler.reasoner.classification_calls == 0


def test_explicit_aggregation_dependencies_bypass_llm_semaphore(monkeypatch):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.dag = GraphWorkflowDAG()
    first = scheduler.dag.add_step("Run pagerank.", "pagerank")
    second = scheduler.dag.add_step(
        "Run betweenness_centrality.",
        "betweenness_centrality",
    )
    merge = scheduler.dag.add_step(
        "Report both rankings and their intersection."
    )
    scheduler.dag.add_dependency(first, merge)
    scheduler.dag.add_dependency(second, merge)

    def fail_dependency_check(**_kwargs):
        raise AssertionError("explicit aggregation invoked semantic inference")

    scheduler.reasoner = SimpleNamespace(
        check_data_dependency=fail_dependency_check
    )

    async def fail_if_called(*_args, **_kwargs):
        raise AssertionError("deterministic dependency resolution entered LLM queue")

    monkeypatch.setattr("aag.engine.scheduler.call_reasoner_async", fail_if_called)
    asyncio.run(scheduler._resolve_data_dependencies_async())

    assert scheduler.dag.get_data_dependency(merge) == {first, second}


def test_semantic_dependency_resolution_still_requires_reasoner():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.dag = GraphWorkflowDAG()
    first = scheduler.dag.add_step("Find candidate accounts.")
    second = scheduler.dag.add_step("Investigate their transaction histories.")
    scheduler.dag.add_dependency(first, second)

    assert scheduler._data_dependency_resolution_requires_reasoner() is True


def test_explicit_algorithm_and_top_k_plan_collapses_to_one_step():
    scheduler = _scheduler_with_algorithms("betweenness_centrality")
    scheduler.reasoner = _SplitAlgorithmAndTopKReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "Compute betweenness centrality for all account nodes using "
        "betweenness_centrality and return the ten highest scores."
    )

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 1
    assert dag.steps[1].question == query
    assert dag.parents_of(1) == []


def test_multiple_explicit_algorithms_preserve_hybrid_dag():
    scheduler = _scheduler_with_algorithms(
        "pagerank",
        "gcn_node_classification",
    )
    scheduler.reasoner = _HybridDagReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "Run pagerank and gcn_node_classification as independent branches with "
        "no dependency, then combine both results."
    )

    assert scheduler._explicit_algorithm_from_query(query) is None
    assert scheduler._explicit_algorithms_from_query(query) == [
        "gcn_node_classification",
        "pagerank",
    ]

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 3
    assert dag.parents_of(1) == []
    assert dag.parents_of(2) == []
    assert set(dag.parents_of(3)) == {1, 2}

    scheduler.dag = dag
    scheduler._find_algorithm(skip_step_ids={1, 2})
    assert dag.steps[3].task_type == GraphAnalysisType.NUMERIC_ANALYSIS
    assert dag.steps[3].graph_algorithm is None


def test_chinese_betweenness_name_is_an_explicit_algorithm_constraint():
    scheduler = _scheduler_with_algorithms("betweenness_centrality", "pagerank")

    assert scheduler._explicit_algorithms_from_query(
        "请计算介数中心性并返回得分最高的十个账户。"
    ) == ["betweenness_centrality"]
    assert scheduler._explicit_algorithm_from_query(
        "请使用中介中心性筛选可疑账户。"
    ) == "betweenness_centrality"


def test_explicit_algorithm_scope_ignores_real_conversation_history():
    scheduler = _scheduler_with_algorithms("betweenness_centrality", "pagerank")
    query = (
        "<CONVERSATION_HISTORY>\n"
        "Turn 1 user: 计算 PageRank。\n"
        "Turn 1 assistant: PageRank 结果。\n"
        "</CONVERSATION_HISTORY>\n"
        "<CURRENT_USER_REQUEST>\n"
        "请再计算介数中心性，列出前 10 名。\n"
        "</CURRENT_USER_REQUEST>"
    )

    assert scheduler._explicit_algorithms_from_query(query) == [
        "betweenness_centrality"
    ]


def test_history_only_followup_bypasses_graph_routing_but_algorithm_turn_does_not():
    scheduler = _scheduler_with_algorithms("betweenness_centrality", "pagerank")
    prefix = (
        "This is a continuing three-turn user session.\n"
        "<CONVERSATION_HISTORY>Prior PageRank and betweenness results."
        "</CONVERSATION_HISTORY>\n<CURRENT_USER_REQUEST>"
    )
    suffix = "</CURRENT_USER_REQUEST>"

    assert scheduler._is_history_only_reasoning_query(
        prefix
        + "请基于上一轮结果计算第一名与第二名的分数差，不要重新运行图算法。"
        + suffix
    )
    assert not scheduler._is_history_only_reasoning_query(
        prefix
        + "请计算 PageRank，使用 alpha=0.85，并列出前 10 名。"
        + suffix
    )
    assert not scheduler._is_history_only_reasoning_query(
        "请基于上一轮结果解释，不要重新运行图算法。"
    )


def test_explicit_algorithm_in_current_turn_forces_graph_workflow_route():
    scheduler = _scheduler_with_algorithms("betweenness_centrality", "pagerank")
    query = (
        "<CONVERSATION_HISTORY>Prior PageRank results.</CONVERSATION_HISTORY>"
        "<CURRENT_USER_REQUEST>请再计算介数中心性并列出前 10 名。"
        "</CURRENT_USER_REQUEST>"
    )

    decision = scheduler._explicit_algorithm_route_decision(query)

    assert decision is not None
    assert decision.query_type.value == "graph"
    assert "betweenness_centrality" in decision.reason
    assert scheduler._explicit_algorithm_route_decision(
        "<CURRENT_USER_REQUEST>只解释已有结果，不要重新运行图算法。"
        "</CURRENT_USER_REQUEST>"
    ) is None


def test_explicit_algorithm_scope_honors_no_recompute_instruction():
    scheduler = _scheduler_with_algorithms("betweenness_centrality", "pagerank")
    queries = [
        (
            "<CURRENT_USER_REQUEST>依据 PageRank 和介数中心性结果进行分组；"
            "不要重新计算图算法。</CURRENT_USER_REQUEST>"
        ),
        (
            "<CURRENT_USER_REQUEST>从两份名单交集中，按介数中心性分数选出"
            "最多 5 个账户；只使用上一轮结果，不要重新计算。"
            "</CURRENT_USER_REQUEST>"
        ),
        (
            "<CURRENT_USER_REQUEST>引用已有 PageRank 结果，不要重新运行。"
            "</CURRENT_USER_REQUEST>"
        ),
    ]

    assert all(not scheduler._explicit_algorithms_from_query(query) for query in queries)


def test_heavy_natural_language_preserves_independent_cpu_gpu_branches():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "gat_node_classification",
    )
    scheduler.reasoner = _HeavyHybridDagReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = heavy_betweenness_gat_workload("cuda:0").query

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 3
    assert dag.parents_of(1) == []
    assert dag.parents_of(2) == []
    assert set(dag.parents_of(3)) == {1, 2}
    assert "betweenness_centrality" in dag.steps[1].question
    assert "k=512" in dag.steps[1].question
    assert "gat_node_classification" in dag.steps[2].question
    assert "prior_sar_count" in dag.steps[2].question


def test_multi_algorithm_plan_restores_each_branch_user_parameters():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "out_degree_centrality",
        "pagerank",
    )
    scheduler.reasoner = _DistortedBetweennessPageRankReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "Build three steps. Step 1: run `betweenness_centrality` with "
        "`k=64`, `normalized=True`, `weight=None`, `endpoints=False`, and "
        "`seed=42`. Step 2: run `pagerank` with `alpha=0.85`, "
        "`max_iter=100`, `tol=1e-6`, and `weight=None`. Step 3 combines "
        "both independent branches in parallel."
    )

    dag = scheduler._build_dag_from_query(query)

    pagerank_question = next(
        step.question for step in dag.steps.values() if "pagerank" in step.question
    )
    betweenness_question = next(
        step.question
        for step in dag.steps.values()
        if "betweenness_centrality" in step.question
    )
    assert "alpha=0.85" in pagerank_question
    assert "seed=42" not in pagerank_question
    assert "k=64" in betweenness_question
    assert "seed=42" in betweenness_question
    aggregation_question = next(
        step.question
        for step in dag.steps.values()
        if len(dag.parents_of(step.step_id)) == 2
    )
    assert aggregation_question.startswith("Step 3 combines")


def test_multi_algorithm_plan_replaces_duplicate_requested_branch():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "pagerank",
    )
    scheduler.reasoner = _DuplicateBetweennessReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "Build three steps. Step 1: run `betweenness_centrality` with "
        "`k=512`, `normalized=True`, `weight=None`, `endpoints=False`, and "
        "`seed=42`. Step 2: run `pagerank` with `alpha=0.85`, "
        "`max_iter=100`, `tol=1e-6`, and `weight=None`. Step 3 combines "
        "both independent branches in parallel."
    )

    dag = scheduler._build_dag_from_query(query)
    branch_questions = [
        step.question
        for step in dag.steps.values()
        if len(dag.parents_of(step.step_id)) < 2
    ]

    assert sum("betweenness_centrality" in question for question in branch_questions) == 1
    assert sum("pagerank" in question for question in branch_questions) == 1
    assert any("k=512" in question for question in branch_questions)
    assert any("alpha=0.85" in question for question in branch_questions)
    aggregation_steps = [
        step
        for step in dag.steps.values()
        if set(dag.parents_of(step.step_id)) == {1, 2}
    ]
    assert len(aggregation_steps) == 1
    assert aggregation_steps[0].question.startswith("Step 3 combines")


def test_exact_step_count_prunes_planner_invented_reductions():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "pagerank",
    )
    scheduler.reasoner = _ExtraReductionReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "Build exactly a three-step DAG workflow. "
        "Step 1: run `betweenness_centrality` with `k=512`. "
        "Step 2: run `pagerank` with `alpha=0.85`. "
        "Step 3 depends on both branches: report both top-ten rankings and "
        "their account-ID intersection."
    )

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 3
    assert all("sum of the PageRank" not in step.question for step in dag.steps.values())
    assert dag.parents_of(1) == []
    assert dag.parents_of(2) == []
    assert set(dag.parents_of(3)) == {1, 2}
    assert dag.steps[3].question.startswith("Step 3 depends on both branches")


def test_explicit_multi_algorithm_request_recovers_malformed_subquery_schema():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "pagerank",
    )
    scheduler.reasoner = _MalformedSubqueriesReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "Build exactly a three-step DAG workflow. "
        "Step 1: run `betweenness_centrality` with `k=512`. "
        "Step 2: run `pagerank` with `alpha=0.85`. "
        "Step 3 depends on both branches: report both top-ten rankings and "
        "their account-ID intersection."
    )

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 3
    assert "betweenness_centrality" in dag.steps[1].question
    assert "pagerank" in dag.steps[2].question
    assert dag.parents_of(1) == []
    assert dag.parents_of(2) == []
    assert set(dag.parents_of(3)) == {1, 2}


def test_chinese_compact_multi_algorithm_request_recovers_malformed_schema():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "pagerank",
    )
    scheduler.reasoner = _MalformedSubqueriesReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "请直接分析当前 AMLSim 交易图。分别计算 PageRank（使用固定参数 "
        "alpha=0.85、max_iter=100、tol=1e-6、weight=None）和介数中心性"
        "（使用固定采样参数 k=512、normalized=True、weight=None、"
        "endpoints=False、seed=42）前 10 名，并比较两份名单。"
    )

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 3
    pagerank_step = next(
        step for step in dag.steps.values() if "pagerank" in step.question.lower()
    )
    betweenness_step = next(
        step
        for step in dag.steps.values()
        if "betweenness_centrality" in step.question
    )
    assert "alpha=0.85" in pagerank_step.question
    assert "k=512" in betweenness_step.question
    assert dag.parents_of(1) == []
    assert dag.parents_of(2) == []
    assert set(dag.parents_of(3)) == {1, 2}
    scheduler.dag = dag
    scheduler._find_algorithm(deterministic_only=True)
    assert dag.data_dependency_requires_reasoner() is False


def test_explicit_multi_algorithm_topk_prunes_duplicate_extraction_steps():
    scheduler = _scheduler_with_algorithms(
        "betweenness_centrality",
        "pagerank",
    )
    scheduler.reasoner = _OverdecomposedRankingReasoner()
    scheduler._get_algorithm_library_info = lambda: "algorithm library"
    scheduler._get_graph_schema_summary = lambda: None
    query = (
        "请分别计算 PageRank（alpha=0.85、max_iter=100、tol=1e-6、"
        "weight=None）和介数中心性（k=512、normalized=True、weight=None、"
        "endpoints=False、seed=42）前 10 名，并比较两份名单。"
    )

    dag = scheduler._build_dag_from_query(query)

    assert len(dag.steps) == 3
    pagerank_step = next(
        step for step in dag.steps.values() if "pagerank" in step.question.lower()
    )
    betweenness_step = next(
        step
        for step in dag.steps.values()
        if "betweenness_centrality" in step.question
    )
    aggregation_step = next(
        step
        for step in dag.steps.values()
        if step not in (pagerank_step, betweenness_step)
    )
    assert "alpha=0.85" in pagerank_step.question
    assert "k=512" in betweenness_step.question
    assert dag.parents_of(pagerank_step.step_id) == []
    assert dag.parents_of(betweenness_step.step_id) == []
    assert set(dag.parents_of(aggregation_step.step_id)) == {
        pagerank_step.step_id,
        betweenness_step.step_id,
    }
    scheduler.dag = dag
    scheduler._find_algorithm(deterministic_only=True)
    assert dag.data_dependency_requires_reasoner() is False


def test_multi_parent_passive_reduction_is_dependency_aggregation():
    step = WorkflowStep(
        step_id=3,
        question=(
            "Find the highest-scoring account ID from the top-ten rankings "
            "of q1 and q2."
        ),
    )

    assert Scheduler._is_dependency_aggregation_step(step, [1, 2])


def test_explicit_gcn_parameters_are_validated_without_llm_guessing():
    scheduler = _scheduler_with_algorithms("gcn_node_classification")
    step = WorkflowStep(
        step_id=1,
        question=(
            "Run gcn_node_classification using `prior_sar_count` as the node "
            "label, two GCN layers, 64 hidden channels, 50 epochs, learning "
            "rate 0.01, an 80/20 split, and device cuda:0."
        ),
        graph_algorithm="gcn_node_classification",
    )

    extraction = scheduler._prepare_parameters_for_execution(
        step=step,
        tool_description="unused for an explicit validated PyG request",
        vertex_schema={"prior_sar_count": "bool"},
        edge_schema={},
        dependency_parameters={},
    )

    assert extraction["parameters"] == {
        "num_layers": 2,
        "hidden_channels": 64,
        "epochs": 50,
        "lr": 0.01,
        "train_ratio": 0.8,
        "node_features": None,
        "node_labels": None,
        "node_labels_field": "prior_sar_count",
        "device": "cuda:0",
    }
    code = extraction["post_processing_code"]["code"]
    assert "suspicious_nodes" in code
    assert "suspicious_node_ids" in code


def test_explicit_betweenness_parameters_are_validated_without_llm_guessing():
    scheduler = _scheduler_with_algorithms("betweenness_centrality")
    step = WorkflowStep(
        step_id=1,
        question=(
            "Run betweenness_centrality exactly once with `k=512`, "
            "`normalized=True`, `weight=None`, `endpoints=False`, and "
            "`seed=42`; retain the ten highest-scoring accounts."
        ),
        graph_algorithm="betweenness_centrality",
    )

    extraction = scheduler._prepare_parameters_for_execution(
        step=step,
        tool_description="unused for explicit validated betweenness",
        vertex_schema={},
        edge_schema={"distance": "float"},
        dependency_parameters={},
    )

    assert extraction["parameters"] == {
        "k": 512,
        "normalized": True,
        "weight": None,
        "endpoints": False,
        "seed": 42,
    }
    assert "top_10_nodes" in extraction["post_processing_code"]["code"]


def test_explicit_betweenness_parameter_validation_rejects_bad_values():
    invalid_questions = (
        "Run betweenness_centrality with k=0.",
        "Run betweenness_centrality with normalized=yes.",
        "Run betweenness_centrality with weight=missing_field.",
        "Run betweenness_centrality with seed=-1.",
    )

    for question in invalid_questions:
        try:
            Scheduler._validated_explicit_betweenness_parameters(
                question,
                {"distance": "float"},
            )
        except ValueError:
            continue
        raise AssertionError(f"Expected explicit parameter validation to fail: {question}")


def test_explicit_null_weight_tolerates_sentence_punctuation():
    parameters = Scheduler._validated_explicit_betweenness_parameters(
        "Run betweenness_centrality with k=64 and weight=None.",
        {},
    )

    assert parameters["weight"] is None


def test_explicit_betweenness_parameters_accept_chinese_delimiters():
    parameters = Scheduler._validated_explicit_betweenness_parameters(
        "介数中心性参数 k=512、normalized=True、weight=None、"
        "endpoints=False、seed=42，列出前十名。",
        {},
    )

    assert parameters == {
        "k": 512,
        "normalized": True,
        "weight": None,
        "endpoints": False,
        "seed": 42,
    }


def test_explicit_pagerank_parameters_are_validated_without_llm_guessing():
    scheduler = _scheduler_with_algorithms("pagerank")
    step = WorkflowStep(
        step_id=1,
        question=(
            "Run pagerank exactly once with `alpha=0.85`, `max_iter=100`, "
            "`tol=1e-6`, and `weight=None`; retain the ten highest-scoring "
            "accounts."
        ),
        graph_algorithm="pagerank",
    )

    extraction = scheduler._prepare_parameters_for_execution(
        step=step,
        tool_description="unused for explicit validated PageRank",
        vertex_schema={},
        edge_schema={"amount": "float"},
        dependency_parameters={},
    )

    assert extraction["parameters"] == {
        "alpha": 0.85,
        "personalization": None,
        "max_iter": 100,
        "tol": 1e-6,
        "nstart": None,
        "weight": None,
        "dangling": None,
    }
    assert "top_10_nodes" in extraction["post_processing_code"]["code"]


def test_explicit_pagerank_parameters_accept_chinese_delimiters():
    parameters = Scheduler._validated_explicit_pagerank_parameters(
        "PageRank 参数 alpha=0.85、max_iter=100、tol=1e-6、weight=None，"
        "列出前十名。",
        {},
    )

    assert parameters == {
        "alpha": 0.85,
        "personalization": None,
        "max_iter": 100,
        "tol": 1e-6,
        "nstart": None,
        "weight": None,
        "dangling": None,
    }


def test_explicit_pagerank_parameter_validation_rejects_bad_scalars():
    invalid_questions = (
        "Run pagerank with alpha=1.1.",
        "Run pagerank with max_iter=0.",
        "Run pagerank with tol=-1e-6.",
        "Run pagerank with weight=missing_field.",
    )

    for question in invalid_questions:
        try:
            Scheduler._validated_explicit_pagerank_parameters(
                question,
                {"amount": "float"},
            )
        except ValueError:
            continue
        raise AssertionError(f"Expected explicit parameter validation to fail: {question}")


def test_explicit_gat_parameters_parse_gat_layer_wording():
    scheduler = _scheduler_with_algorithms("gat_node_classification")
    step = WorkflowStep(
        step_id=2,
        question=(
            "Run gat_node_classification using prior_sar_count as the node "
            "label, 3 GAT layers, 128 hidden channels, 100 epochs, learning "
            "rate 0.005, an 80/20 split, and device cuda:0."
        ),
        graph_algorithm="gat_node_classification",
    )

    extraction = scheduler._prepare_parameters_for_execution(
        step=step,
        tool_description="unused for explicit validated GAT",
        vertex_schema={"prior_sar_count": "int"},
        edge_schema={},
        dependency_parameters={},
    )

    assert extraction["parameters"]["num_layers"] == 3
    assert extraction["parameters"]["hidden_channels"] == 128
    assert extraction["parameters"]["epochs"] == 100
    assert extraction["parameters"]["lr"] == 0.005
    assert extraction["parameters"]["device"] == "cuda:0"


def test_deterministic_dependency_aggregation_uses_complete_outputs():
    output_schema, code_result = Scheduler._deterministic_dependency_aggregation(
        "Report the intersection between PageRank Top-10 and suspicious IDs.",
        {
            "top_10_nodes": {"1": 0.3, "2": 0.2, "3": 0.1},
            "suspicious_node_ids": ["2", "3", "99"],
            "original_result": {
                "test_accuracy": 0.75,
                "final_loss": 0.4,
                "device": "cuda:0",
            },
        },
    )

    assert output_schema["fields"]["intersection"]["type"] == "list"
    assert code_result["result"] == {
        "ranking_algorithm": "pagerank",
        "ranking_top_10": {"1": 0.3, "2": 0.2, "3": 0.1},
        "gnn_algorithm": "gnn_node_classification",
        "gnn_metrics": {
            "test_accuracy": 0.75,
            "final_loss": 0.4,
            "device": "cuda:0",
        },
        "pagerank_top_10": {"1": 0.3, "2": 0.2, "3": 0.1},
        "gcn_metrics": {
            "test_accuracy": 0.75,
            "final_loss": 0.4,
            "device": "cuda:0",
        },
        "intersection": ["2", "3"],
        "intersection_count": 2,
    }


def test_deterministic_dependency_aggregation_supports_betweenness_and_gat():
    output_schema, code_result = Scheduler._deterministic_dependency_aggregation(
        "Report the betweenness top ten, GAT metrics, and their intersection.",
        {
            "step_1_top_10_nodes": {"a": 0.3, "b": 0.2, "c": 0.1},
            "step_1_original_result": {"a": 0.3, "b": 0.2, "c": 0.1},
            "step_2_suspicious_node_ids": ["b", "x"],
            "step_2_original_result": {
                "backbone": "gat",
                "test_accuracy": 0.8,
                "final_loss": 0.25,
                "device": "cuda:0",
                "gpu_kernel_ms": 1234.5,
                "num_layers": 3,
            },
        },
    )

    assert output_schema["fields"]["gnn_metrics"]["type"] == "dict"
    assert code_result["result"] == {
        "ranking_algorithm": "betweenness_centrality",
        "ranking_top_10": {"a": 0.3, "b": 0.2, "c": 0.1},
        "gnn_algorithm": "gat_node_classification",
        "gnn_metrics": {
            "backbone": "gat",
            "test_accuracy": 0.8,
            "final_loss": 0.25,
            "device": "cuda:0",
            "gpu_kernel_ms": 1234.5,
            "num_layers": 3,
        },
        "intersection": ["b"],
        "intersection_count": 1,
    }


def test_deterministic_dependency_aggregation_derives_top_ten_from_raw_scores():
    raw_scores = {f"account-{index:02d}": float(index) for index in range(12)}
    output_schema, code_result = Scheduler._deterministic_dependency_aggregation(
        "Report the betweenness top ten, GAT metrics, and their intersection.",
        {
            "step_1_original_result": raw_scores,
            "step_2_suspicious_node_ids": ["account-11", "account-05"],
            "step_2_original_result": {
                "backbone": "gat",
                "test_accuracy": 0.8,
                "final_loss": 0.25,
                "device": "cuda:0",
            },
        },
    )

    assert output_schema["fields"]["ranking_top_10"]["type"] == "dict"
    assert list(code_result["result"]["ranking_top_10"]) == [
        "account-11",
        "account-10",
        "account-09",
        "account-08",
        "account-07",
        "account-06",
        "account-05",
        "account-04",
        "account-03",
        "account-02",
    ]
    assert code_result["result"]["intersection"] == [
        "account-11",
        "account-05",
    ]


def test_deterministic_dependency_aggregation_merges_cpu_rankings():
    output_schema, code_result = Scheduler._deterministic_dependency_aggregation(
        "Report both rankings and their account-ID intersection.",
        {
            "step_1_top_10_nodes": {"a": 0.4, "b": 0.3, "c": 0.2},
            "step_2_top_10_nodes": {"b": 0.9, "c": 0.8, "d": 0.7},
            "step_3_top_10_nodes": {"b": 0.6, "c": 0.5, "e": 0.4},
        },
    )

    assert output_schema["fields"]["top_10_results"]["type"] == "dict"
    assert code_result["result"] == {
        "top_10_results": {
            "step_1_top_10_nodes": {"a": 0.4, "b": 0.3, "c": 0.2},
            "step_2_top_10_nodes": {"b": 0.9, "c": 0.8, "d": 0.7},
            "step_3_top_10_nodes": {"b": 0.6, "c": 0.5, "e": 0.4},
        },
        "intersection": ["b", "c"],
        "intersection_count": 2,
    }


def test_deterministic_dependency_aggregation_recognizes_chinese_comparison():
    _schema, code_result = Scheduler._deterministic_dependency_aggregation(
        "比较刚才两份榜单有哪些共同账户。",
        {
            "step_1_top_10_nodes": {"a": 0.3, "b": 0.2},
            "step_2_top_10_nodes": {"b": 0.4, "c": 0.1},
        },
    )

    assert code_result["result"]["intersection"] == ["b"]
    assert code_result["result"]["intersection_count"] == 1


def test_deterministic_dependency_aggregation_merges_raw_and_cpu_ranking():
    raw_scores = {f"account-{index:02d}": float(index) for index in range(12)}
    execution_data = {
        "step_1_original_result": raw_scores,
        "step_2_top_10_nodes": {
            "account-11": 0.9,
            "account-07": 0.8,
            "other": 0.7,
        },
    }
    original_data = {
        key: dict(value) for key, value in execution_data.items()
    }

    output_schema, code_result = Scheduler._deterministic_dependency_aggregation(
        "Report both top-ten rankings and their account-ID intersection.",
        execution_data,
    )

    assert output_schema["fields"]["top_10_results"]["type"] == "dict"
    derived = code_result["result"]["top_10_results"][
        "step_1_top_10_nodes"
    ]
    assert list(derived) == [
        "account-11",
        "account-10",
        "account-09",
        "account-08",
        "account-07",
        "account-06",
        "account-05",
        "account-04",
        "account-03",
        "account-02",
    ]
    assert code_result["result"]["intersection"] == [
        "account-11",
        "account-07",
    ]
    assert execution_data == original_data


def test_deterministic_dependency_aggregation_merges_two_raw_rankings():
    _, code_result = Scheduler._deterministic_dependency_aggregation(
        "Compare both rankings and report their intersection.",
        {
            "step_1_original_result": {"a": 3.0, "b": 2.0, "c": 1.0},
            "step_2_original_result": {"b": 5.0, "c": 4.0, "d": 3.0},
        },
    )

    assert code_result["success"] is True
    assert code_result["result"]["intersection"] == ["a", "b", "c"][-2:]
    assert set(code_result["result"]["top_10_results"]) == {
        "step_1_top_10_nodes",
        "step_2_top_10_nodes",
    }


def test_deterministic_dependency_aggregation_does_not_treat_gnn_metrics_as_ranking():
    result = Scheduler._deterministic_dependency_aggregation(
        "Compare the ranking and model output intersection.",
        {
            "step_1_original_result": {"a": 3.0, "b": 2.0},
            "step_2_original_result": {
                "backbone": "gat",
                "test_accuracy": 0.8,
                "device": "cuda:0",
            },
        },
    )

    assert result is None


def test_final_report_compaction_removes_large_id_lists_only_from_copy():
    suspicious_ids = [str(node_id) for node_id in range(1000)]
    original = {
        "original_result": {"a": 1.5, "b": 2.5},
        "test_accuracy": 0.94,
        "suspicious_node_ids": suspicious_ids,
        "intersection": ["1", "2"],
    }

    compact = Scheduler._compact_result_for_final_report(original)

    assert compact == {
        "test_accuracy": 0.94,
        "intersection": ["1", "2"],
        "original_result_count": 2,
        "original_result_sum": 4.0,
        "suspicious_node_ids_count": 1000,
    }
    assert original["suspicious_node_ids"] is suspicious_ids
    assert "original_result" in original


def test_deterministic_ranking_report_bypasses_final_llm_queue():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.dag = GraphWorkflowDAG()
    for step_id in (1, 2, 3):
        scheduler.dag.steps[step_id] = WorkflowStep(
            step_id=step_id,
            question=(
                f"Step {step_id}: run `pagerank` exactly once."
                if step_id == 1
                else f"Step {step_id}: run `betweenness_centrality` exactly once."
                if step_id == 2
                else "Report both rankings and their intersection."
            ),
            status="success",
        )
    scheduler.reasoner = SimpleNamespace(
        generate_answer_from_algorithm_result=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("deterministic report entered the final LLM queue")
        )
    )
    blocks = {
        "1": {"question": scheduler.dag.steps[1].question, "tool_result": {"result": {}}},
        "2": {"question": scheduler.dag.steps[2].question, "tool_result": {"result": {}}},
        "3": {
            "question": scheduler.dag.steps[3].question,
            "tool_result": {
                "result": {
                    "top_10_results": {
                        "step_1_top_10_nodes": {"a": 0.2, "b": 0.1},
                        "step_2_top_10_nodes": {"b": 0.3, "c": 0.15},
                    },
                    "intersection": ["b"],
                    "intersection_count": 1,
                }
            },
        },
    }

    report = asyncio.run(scheduler._finalize_algorithm_pipeline(blocks))

    assert "`pagerank` top 10" in report
    assert "`betweenness_centrality` top 10" in report
    assert "| 1 | `a` | 0.2 |" in report
    assert "- IDs: `b`" in report
    assert "intersection contains 1 account(s)" in report


def test_deterministic_ranking_report_reconstructs_missing_aggregation_shape():
    blocks = {
        "1": {
            "question": "Step 1: run `pagerank` exactly once.",
            "tool_result": {
                "result": {"top_10_nodes": {"a": 0.2, "b": 0.1}}
            },
        },
        "2": {
            "question": "Step 2: run `betweenness_centrality` exactly once.",
            "tool_result": {
                "result": {"top_10_nodes": {"b": 0.3, "c": 0.15}}
            },
        },
        "3": {
            "question": "Report both rankings.",
            "tool_result": {"result": {"unexpected_summary": True}},
        },
    }

    report = Scheduler._deterministic_ranking_report(blocks)

    assert report is not None
    assert "`pagerank` top 10" in report
    assert "`betweenness_centrality` top 10" in report
    assert "- IDs: `b`" in report
    assert "intersection contains 1 account(s)" in report


def test_deterministic_ranking_report_handles_one_top_ten_branch():
    blocks = {
        "1": {
            "question": "Step 1: run `pagerank` exactly once.",
            "tool_result": {
                "result": {"top_10_nodes": {"a": 0.2, "b": 0.1}}
            },
        }
    }

    report = Scheduler._deterministic_ranking_report(blocks)

    assert report is not None
    assert "`pagerank` top 10" in report
    assert "| 1 | `a` | 0.2 |" in report
    assert "Account-ID intersection" not in report
    assert "Computed one top-ten graph ranking" in report


def test_explicit_top_ten_ranking_uses_validated_postprocessing(monkeypatch):
    step = WorkflowStep(
        step_id=1,
        question=(
            "Run degree_centrality exactly once and retain the ten "
            "highest-scoring accounts."
        ),
        graph_algorithm="degree_centrality",
    )

    postprocess = Scheduler._deterministic_top_ten_post_processing(step)

    assert postprocess is not None
    assert postprocess["backend_result_requirement"] == {"mode": "topk", "k": 10}
    assert "list(sorted" in postprocess["code"]
    assert "[:10]" in postprocess["code"]
    namespace = {}
    exec(postprocess["code"], namespace)
    assert namespace["process"]({"a": 0.1, "b": 0.3, "c": 0.2}) == {
        "original_result": {"a": 0.1, "b": 0.3, "c": 0.2},
        "top_10_nodes": {"b": 0.3, "c": 0.2, "a": 0.1},
    }

    monkeypatch.setenv("YIGRAPH_NATIVE_RESULT_MODE", "topk")
    compact = Scheduler._parameters_with_backend_result_requirement(
        {"alpha": 0.85}, postprocess
    )
    assert compact["alpha"] == 0.85
    assert compact["yigraph_result_mode"] == "topk"
    assert compact["yigraph_top_k"] == 10

    monkeypatch.setenv("YIGRAPH_NATIVE_RESULT_MODE", "full")
    full = Scheduler._parameters_with_backend_result_requirement(
        {"alpha": 0.85}, postprocess
    )
    assert full == {"alpha": 0.85}


def test_chinese_top_ten_ranking_uses_validated_postprocessing():
    for question in (
        "计算 PageRank，列出排名前 10 的账户及分数。",
        "计算介数中心性并给出前10名。",
    ):
        step = WorkflowStep(
            step_id=1,
            question=question,
            graph_algorithm=(
                "pagerank" if "PageRank" in question else "betweenness_centrality"
            ),
        )

        postprocess = Scheduler._deterministic_top_ten_post_processing(step)

        assert postprocess is not None
        assert postprocess["backend_result_requirement"] == {"mode": "topk", "k": 10}


def test_postprocessing_validator_rejects_graph_recomputation():
    Scheduler._validate_post_processing_code(
        "def process(data):\n    return dict(sorted(data.items()))",
        "betweenness_centrality",
    )

    invalid_examples = [
        "def process(data):\n    return nx.betweenness_centrality(G)",
        "import networkx\ndef process(data):\n    return data",
        "def process(data):\n    return betweenness_centrality(data)",
    ]
    for code in invalid_examples:
        try:
            Scheduler._validate_post_processing_code(
                code,
                "betweenness_centrality",
            )
        except ValueError:
            continue
        raise AssertionError(f"Expected graph recomputation to be rejected: {code}")
