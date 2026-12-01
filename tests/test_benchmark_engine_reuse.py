"""Fast lifecycle tests for homogeneous scale-sweep engine reuse."""

import asyncio
import json
from types import SimpleNamespace

from scripts.workload_benchmark_common import (
    BenchmarkEngineSession,
    WorkloadSpec,
    homogeneous_plan,
)


class _Serializable:
    def __init__(self, value):
        self.value = value

    def to_dict(self):
        return dict(self.value)


class _FakeComputingEngine:
    def __init__(self):
        self._initialized = False
        self.clients = {}
        self.configure_calls = []
        self.initialize_calls = []
        self.graph_initialize_calls = []

    def configure_graph_init_policy(self, policy):
        self.configure_calls.append(policy)

    async def initialize(self, required_engines=None):
        self.initialize_calls.append(set(required_engines or ()))
        self.clients = {name: object() for name in required_engines or ()}
        self._initialized = True

    async def ensure_graph_initialized(
        self,
        algorithm,
        payload,
        *,
        global_graph,
        is_global_graph,
    ):
        self.graph_initialize_calls.append(
            (algorithm, payload, global_graph, is_global_graph)
        )
        return {"success": True, "algorithm": algorithm}


class _FakeEngine:
    def __init__(self, *, shutdown_failure=False):
        self.computing = _FakeComputingEngine()
        graph = SimpleNamespace(
            vertices=[_Serializable({"vid": "a", "properties": {}})],
            edges=[
                _Serializable(
                    {"src": "a", "dst": "a", "rank": None, "properties": {}}
                )
            ],
        )
        self.scheduler = SimpleNamespace(
            computing_engine=self.computing,
            global_graph=graph,
            current_graph_dataset=_Serializable({"name": "fake"}),
        )
        self.shutdown_failure = shutdown_failure
        self.dataset_calls = []
        self.run_calls = []
        self.shutdown_calls = 0

    def specific_dataset(self, dataset, dataset_type):
        self.dataset_calls.append((dataset, dataset_type))
        return True

    async def run(self, query, mode="normal", **kwargs):
        self.run_calls.append({"query": query, "mode": mode, **kwargs})
        return {"query": query, "request_id": kwargs.get("request_id")}

    async def shutdown(self):
        self.shutdown_calls += 1
        if self.shutdown_failure:
            raise RuntimeError("synthetic shutdown failure")


def test_one_engine_is_reused_across_independent_scale_reports(tmp_path):
    fake_engine = _FakeEngine()

    async def exercise():
        session = BenchmarkEngineSession(
            dataset="LargeAML",
            dataset_type="graph",
            graph_init_policy="preload-global",
            initialize_pyg=True,
            reuse_across_cases=True,
            engine_factory=lambda: fake_engine,
        )
        await session.start()
        workload = WorkloadSpec(
            name="hybrid",
            query="Run one controlled CPU-GPU DAG.",
            requires_pyg=True,
        )
        first_path = tmp_path / "hybrid-1u-r1.json"
        second_path = tmp_path / "hybrid-2u-r1.json"
        first = await session.run_case(
            request_plan=homogeneous_plan(workload, 1, 1),
            execution="shared",
            timeout_s=5,
            warmup_rounds=1,
            output_path=first_path,
            metadata={"experiment": "homogeneous", "workload": "hybrid"},
        )
        second = await session.run_case(
            request_plan=homogeneous_plan(workload, 2, 1),
            execution="shared",
            timeout_s=5,
            warmup_rounds=1,
            output_path=second_path,
            metadata={"experiment": "homogeneous", "workload": "hybrid"},
        )

        assert fake_engine.shutdown_calls == 0
        assert first["initialization_included"] is True
        assert first["initialization_s"] >= 0
        assert second["initialization_included"] is False
        assert second["initialization_s"] == 0
        assert all(
            value == 0 for value in second["initialization_breakdown_s"].values()
        )
        assert first["engine_session"]["session_id"] == second["engine_session"][
            "session_id"
        ]
        assert first["engine_session"]["case_index"] == 1
        assert second["engine_session"]["case_index"] == 2

        # The workload is warmed once on first use, followed by one measured
        # request in the 1-user case and two in the 2-user case.
        warmups = [call for call in fake_engine.run_calls if "request_id" not in call]
        measured = [call for call in fake_engine.run_calls if "request_id" in call]
        assert len(warmups) == 1
        assert {call["request_id"] for call in measured} == {
            "hybrid-1u-r1-u1-r1",
            "hybrid-2u-r1-u1-r1",
            "hybrid-2u-r1-u2-r1",
        }

        await session.close()
        await session.close()
        session.finalize_reports()
        return session, first_path, second_path

    session, first_path, second_path = asyncio.run(exercise())

    assert fake_engine.dataset_calls == [("LargeAML", "graph")]
    assert fake_engine.computing.configure_calls == ["preload-global"]
    assert fake_engine.computing.initialize_calls == [{"networkx", "pyg"}]
    assert [
        call[0] for call in fake_engine.computing.graph_initialize_calls
    ] == ["initialize_graph", "initialize_graph_pyg"]
    assert fake_engine.shutdown_calls == 1
    assert session.lifecycle_summary()["completed_cases"] == 2

    for report_path in (first_path, second_path):
        persisted = json.loads(report_path.read_text(encoding="utf-8"))
        assert persisted["shutdown_error"] is None
        assert persisted["engine_session"]["shutdown"] == {
            "status": "completed",
            "error": None,
        }


def test_one_shutdown_failure_is_written_to_all_case_reports(tmp_path):
    fake_engine = _FakeEngine(shutdown_failure=True)

    async def exercise():
        session = BenchmarkEngineSession(
            dataset="LargeAML",
            dataset_type="graph",
            graph_init_policy="preload-global",
            initialize_pyg=False,
            reuse_across_cases=True,
            engine_factory=lambda: fake_engine,
        )
        await session.start()
        workload = WorkloadSpec(name="cpu", query="Run CPU graph analysis.")
        report_path = tmp_path / "cpu-1u-r1.json"
        report = await session.run_case(
            request_plan=homogeneous_plan(workload, 1, 1),
            execution="shared",
            timeout_s=5,
            warmup_rounds=0,
            output_path=report_path,
            metadata={},
        )
        shutdown_error = await session.close()
        session.finalize_reports()
        return report, report_path, shutdown_error

    report, report_path, shutdown_error = asyncio.run(exercise())

    assert shutdown_error == "RuntimeError: synthetic shutdown failure"
    assert fake_engine.shutdown_calls == 1
    assert report["shutdown_error"] == shutdown_error
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["engine_session"]["shutdown"] == {
        "status": "error",
        "error": shutdown_error,
    }
