"""Tests for concurrent request-level Scheduler state isolation."""

import asyncio
from types import SimpleNamespace

from aag.engine.aag_engine import AAGEngine
from aag.engine.scheduler import Scheduler
from aag.models.graph_workflow_dag import GraphWorkflowDAG


def test_scheduler_fork_shares_services_but_not_workflow_state():
    base = Scheduler.__new__(Scheduler)
    base.reasoner = object()
    base.computing_engine = object()
    base.expert_search_engine = object()
    base.dataset_manager = object()
    base.router = object()
    base.rag_engine = object()
    base.graph_rag_engine = None
    base.current_dataset_name = "AMLSim1K"
    base.current_dataset = [object()]
    base.current_graph_dataset = object()
    base.global_graph = object()
    base.dag = GraphWorkflowDAG()
    base.query_id_mapping = {"q1": 1}
    base.on_step_start = object()
    base.on_step_end = object()
    base.error_recovery = object()
    base.data_dependency_resolver = SimpleNamespace(
        global_vertices=["a", "b"],
        global_edges=[("a", "b")],
    )

    first = base.fork_request_context()
    second = base.fork_request_context()

    assert first is not second
    assert first.computing_engine is base.computing_engine
    assert first.reasoner is base.reasoner
    assert first.global_graph is base.global_graph
    assert first.dag is None and second.dag is None
    assert first.query_id_mapping == {} and second.query_id_mapping == {}
    assert first.error_recovery is not second.error_recovery
    assert first.data_dependency_resolver is not second.data_dependency_resolver
    assert first.data_dependency_resolver.global_vertices == ["a", "b"]
    assert first.on_step_start is None and first.on_step_end is None


def test_aag_engine_normal_requests_use_distinct_scheduler_contexts():
    class RequestContext:
        def __init__(self, context_id):
            self.context_id = context_id

        async def execute(self, query, mode, callback):
            await asyncio.sleep(0)
            return self.context_id, query, mode, callback

    class BaseScheduler:
        def __init__(self):
            self.contexts = []

        def fork_request_context(self):
            context = RequestContext(len(self.contexts) + 1)
            self.contexts.append(context)
            return context

    engine = AAGEngine.__new__(AAGEngine)
    engine.scheduler = BaseScheduler()

    async def run_concurrently():
        return await asyncio.gather(
            engine.run("first"),
            engine.run("second"),
        )

    results = asyncio.run(run_concurrently())

    assert results == [
        (1, "first", "normal", None),
        (2, "second", "normal", None),
    ]
    assert len(engine.scheduler.contexts) == 2
