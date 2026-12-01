"""Regression tests for post-processing retries after graph computation."""

import asyncio
from types import SimpleNamespace

from aag.computing_engine.computing_engine import ComputingEngine
from aag.computing_engine.code_executor import DynamicCodeExecutor
from aag.engine.scheduler import Scheduler
from aag.error_recovery.error_manager import ErrorRecovery
from aag.models.task_types import GraphAnalysisType


def test_apply_post_processing_preserves_raw_scalar_on_failure():
    engine = ComputingEngine.__new__(ComputingEngine)
    engine.execute_code = lambda *_args, **_kwargs: {
        "success": False,
        "error": "bool object is not subscriptable",
    }
    raw_result = {
        "algorithm": "run_is_directed_acyclic_graph",
        "success": True,
        "result": False,
        "summary": "DAG check completed",
    }

    result = engine.apply_post_processing(
        raw_result,
        "def process(data):\n    return data['G']",
    )

    assert result["success"] is False
    assert result["raw_result"] == raw_result
    assert raw_result["result"] is False


def test_numeric_code_receives_only_declared_dependency_fields():
    executor = DynamicCodeExecutor(auto_install=False)
    result = executor.execute(
        "def process(step_1_original_result):\n"
        "    return {'count': len(step_1_original_result)}",
        {
            "step_1_original_result": {"a": 1, "b": 2},
            "original_result": {"compatibility_alias": True},
            "unrelated_metadata": "must not be forwarded",
        },
        is_numeric_analysis=True,
    )
    assert result == {"count": 2}


class _FakeStep:
    def __init__(self):
        self.step_id = 1
        self.question = "Check whether the graph is a DAG and return the boolean."
        self.task_type = GraphAnalysisType.GRAPH_ALGORITHM
        self.graph_algorithm = "is_directed_acyclic_graph"
        self.status = "pending"
        self.error = None
        self.saved_result = None

    def add_algorithm_result(self, **kwargs):
        self.saved_result = kwargs


class _FakeDAG:
    def __init__(self, step):
        self.steps = {1: step}

    def topological_order(self):
        return [1]

    def parents_of(self, _step_id):
        return []

    def set_running(self, step_id):
        self.steps[step_id].status = "running"

    def set_success(self, step_id):
        self.steps[step_id].status = "success"


class _FakeComputingEngine:
    def __init__(self):
        self.algorithm_calls = 0
        self.postprocess_calls = 0

    async def get_algorithm_description(self, _algorithm):
        return "returns bool", {
            "name": "run_is_directed_acyclic_graph",
            "engine": "networkx",
            "output_params": {
                "type": "any",
                "description": "bool: True for a DAG, otherwise False",
            },
        }

    async def run_algorithm(self, _algorithm, _parameters, post_processing_code, **_kwargs):
        self.algorithm_calls += 1
        assert post_processing_code is None
        return {
            "algorithm": "run_is_directed_acyclic_graph",
            "success": True,
            "result": False,
            "summary": "DAG check completed",
        }

    def apply_post_processing(self, raw_result, code, **_kwargs):
        self.postprocess_calls += 1
        if code == "bad-code":
            return {
                "success": False,
                "error": "Post-processing code execution failed",
                "raw_result": dict(raw_result),
            }
        assert code == "good-code"
        return dict(raw_result)


def test_postprocessing_retry_does_not_rerun_graph_algorithm():
    scheduler = Scheduler.__new__(Scheduler)
    step = _FakeStep()
    scheduler.dag = _FakeDAG(step)
    scheduler.computing_engine = _FakeComputingEngine()
    scheduler.error_recovery = ErrorRecovery()
    scheduler.global_graph = SimpleNamespace(
        get_vertex_properties_schema=lambda: {},
        get_edge_properties_schema=lambda: {},
    )
    scheduler.data_dependency_resolver = None
    scheduler.on_step_start = None
    scheduler.on_step_end = None
    scheduler.reasoner = SimpleNamespace(
        generate_answer_from_algorithm_result=lambda **_kwargs: "final report"
    )

    async def prepare_graph(**_kwargs):
        return [], []

    scheduler._prepare_graph_for_execution = prepare_graph

    def prepare_parameters(**kwargs):
        code = "good-code" if kwargs.get("error_history") else "bad-code"
        return {
            "parameters": {},
            "post_processing_code": {
                "code": code,
                "is_calculate": False,
                "output_schema": {},
            },
        }

    scheduler._prepare_parameters_for_execution = prepare_parameters

    result = asyncio.run(scheduler._run_algorithm_pipeline2())

    assert result == "final report"
    assert scheduler.computing_engine.algorithm_calls == 1
    assert scheduler.computing_engine.postprocess_calls == 2
    assert step.status == "success"
    assert step.saved_result["tool_result_data"] is False


if __name__ == "__main__":
    test_apply_post_processing_preserves_raw_scalar_on_failure()
    test_postprocessing_retry_does_not_rerun_graph_algorithm()
