"""Fast tests for the large-graph fixed mixed CPU-GPU profile."""

from __future__ import annotations

import argparse
import asyncio
import json

from scripts import run_fixed_mixed_workload as mixed
from scripts.workload_benchmark_common import fixed_mixed_plan


def test_bankc_heavy_profile_is_equal_bounded_and_fully_parameterized():
    workloads = mixed.bankc_heavy_cpu_gpu_dag_workloads(
        "cuda:2",
        betweenness_k=77,
        gnn_epochs=13,
        gnn_hidden_channels=48,
        gnn_layers=3,
    )

    assert [workload.name for workload in workloads] == [
        "bounded_betweenness_pagerank_dag",
        "hybrid_cpu_gpu_stress_dag",
        "hybrid_betweenness_gat_dag",
    ]
    assert [workload.weight for workload in workloads] == [1, 1, 1]
    assert [workload.requires_pyg for workload in workloads] == [False, True, True]

    combined_query = "\n".join(workload.query for workload in workloads)
    assert "closeness_centrality" not in combined_query
    assert "exact computation without node sampling" not in combined_query
    assert combined_query.count("`k=77`") == 2
    assert "3 GCN layers" in workloads[1].query
    assert "3 GAT layers" in workloads[2].query
    for workload in workloads[1:]:
        assert "48 hidden channels" in workload.query
        assert "13 epochs" in workload.query
        assert "device `cuda:2`" in workload.query

    _, counts = fixed_mixed_plan(workloads, users=2, requests_per_user=3, seed=9)
    assert counts == {workload.name: 2 for workload in workloads}


def test_fixed_mixed_scale_sweep_reuses_one_engine_and_promotes_preload(
    monkeypatch,
    tmp_path,
):
    events: dict[str, object] = {
        "sessions": [],
        "start": 0,
        "close": 0,
        "finalize": 0,
        "cases": [],
    }

    class FakeSession:
        def __init__(self, **kwargs):
            events["sessions"].append(kwargs)
            self.closed = False

        async def start(self):
            events["start"] += 1

        async def run_case(self, **kwargs):
            events["cases"].append(kwargs)
            return {
                "summary": {"failed": 0, "succeeded": 3},
                "shutdown_error": None,
            }

        async def close(self):
            events["close"] += 1
            self.closed = True
            return None

        def finalize_reports(self):
            events["finalize"] += 1

        def lifecycle_summary(self):
            return {
                "status": "closed" if self.closed else "started",
                "completed_cases": len(events["cases"]),
            }

    args = argparse.Namespace(
        profile="bankc-heavy-cpu-gpu-dag",
        users=[1, 2],
        requests_per_user=3,
        repetitions=1,
        warmup_rounds=0,
        seed=2026,
        dataset="AMLSimBankC",
        dataset_type="graph",
        timeout=30.0,
        execution="shared",
        graph_init_policy="per-step",
        reuse_engine_across_scales=True,
        pyg_device="cuda:0",
        stress_gcn_epochs=500,
        stress_gcn_hidden_channels=128,
        stress_gcn_layers=3,
        heavy_betweenness_k=128,
        heavy_gnn_epochs=10,
        heavy_gnn_hidden_channels=32,
        heavy_gnn_layers=2,
        llm_final_answer_num_predict=384,
        output_dir=tmp_path,
    )
    monkeypatch.setattr(mixed, "parse_args", lambda: args)
    monkeypatch.setattr(mixed, "BenchmarkEngineSession", FakeSession)
    monkeypatch.setattr(mixed, "validate_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(mixed, "install_execution_logging", lambda path: path)
    monkeypatch.setattr(
        mixed,
        "collect_runtime_metadata",
        lambda: {
            "git": {"sha": "test", "dirty": False},
            "environment": {"CUDA_VISIBLE_DEVICES": None},
        },
    )
    monkeypatch.setattr(
        mixed,
        "run_benchmark",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("one-engine-per-case path must not be used")
        ),
    )
    monkeypatch.setattr(
        mixed,
        "write_summary_csv",
        lambda reports, path: path.write_text(str(len(reports)), encoding="utf-8"),
    )

    assert asyncio.run(mixed.main()) == 0

    assert len(events["sessions"]) == 1
    assert events["sessions"][0] == {
        "dataset": "AMLSimBankC",
        "dataset_type": "graph",
        "graph_init_policy": "preload-global",
        "initialize_pyg": True,
        "reuse_across_cases": True,
    }
    assert events["start"] == 1
    assert events["close"] == 1
    assert events["finalize"] == 1
    assert len(events["cases"]) == 2

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["requested_graph_init_policy"] == "per-step"
    assert manifest["graph_init_policy"] == "preload-global"
    assert manifest["reuse_engine_across_scales"] is True
    assert manifest["cold_start_accounting"] == "once_per_engine_session"
    assert manifest["bankc_heavy"] == {
        "betweenness_k": 128,
        "gnn_epochs": 10,
        "gnn_hidden_channels": 32,
        "gnn_layers": 2,
    }
    assert manifest["engine_session"] == {
        "status": "closed",
        "completed_cases": 2,
    }
