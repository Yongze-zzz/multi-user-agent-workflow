"""Tests for the structured benchmark stage log summarizer."""

from __future__ import annotations

import csv
import json

from scripts.summarize_stage_traces import summarize


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_summarize_separates_durations_from_kernel_metrics(tmp_path):
    events = [
        {"event": "start", "stage": "request.total", "request_id": "r1", "trace_id": "t1", "tenant_id": "u1", "workload": "hybrid"},
        {"event": "end", "stage": "llm.rewrite_query", "request_id": "r1", "workload": "hybrid", "wall_s": 1.25},
        {"event": "end", "stage": "llm.queue", "request_id": "r1", "workload": "hybrid", "wall_s": 0.75},
        {"event": "end", "stage": "workflow.plan_dag", "request_id": "r1", "workload": "hybrid", "wall_s": 0.5},
        {"event": "end", "stage": "workflow.execute_dag", "request_id": "r1", "workload": "hybrid", "wall_s": 2.0},
        {"event": "end", "stage": "graph.serialize", "request_id": "r1", "workload": "hybrid", "wall_s": 0.1},
        {"event": "end", "stage": "graph.initialize", "request_id": "r1", "workload": "hybrid", "wall_s": 0.2},
        {"event": "end", "stage": "mcp.wait", "tool": "run_initialize_graph", "request_id": "r1", "workload": "hybrid", "wall_s": 0.19},
        {"event": "metric", "stage": "graph.initialize_service_metrics", "request_id": "r1", "workload": "hybrid", "step_id": "1", "engine": "networkx", "tool": "run_initialize_graph", "worker_pid": 1234, "vertex_count": 10, "edge_count": 20, "graph_decode_wall_s": 0.04, "graph_build_wall_s": 0.05, "graph_info_wall_s": 0.01, "graph_initialize_service_wall_s": 0.1, "client_to_service_start_s": 0.06, "service_to_client_resume_s": 0.03, "mcp_round_trip_s": 0.19},
        {"event": "metric", "stage": "graph.initialize_cache", "request_id": "r1", "workload": "hybrid", "step_id": "1", "engine": "networkx", "policy": "preload_global", "cache_hit": False, "initialization_skipped": False},
        {"event": "metric", "stage": "graph.initialize_cache", "request_id": "r1", "workload": "hybrid", "step_id": "2", "engine": "networkx", "policy": "preload_global", "cache_hit": True, "initialization_skipped": True},
        {"event": "metric", "stage": "compute.kernel_metrics", "request_id": "r1", "workload": "hybrid", "step_id": "1", "algorithm": "pagerank", "device": "cpu", "cpu_kernel_wall_s": 0.3, "cpu_kernel_process_s": 0.25, "execution_backend": "native_cpu_openmp", "native_operator": "pagerank_unweighted", "native_threads": 8, "native_kernel_wall_s": 0.2, "native_admission_wait_s": 0.03, "native_admission_limit": 5, "native_admission_resource": "cpu", "wall_s": 999},
        {"event": "metric", "stage": "compute.kernel_metrics", "request_id": "r1", "workload": "hybrid", "step_id": "2", "algorithm": "gcn_node_classification", "device": "cuda:0", "execution_backend": "torch_pyg_cuda", "torch_intraop_threads": 4, "torch_interop_threads": 1, "gpu_kernel_ms": 17.5, "task_wall_s": 0.4, "cuda_physical_selector": "1", "worker_pid": 4321},
        {"event": "end", "stage": "request.total", "request_id": "r1", "workload": "hybrid", "wall_s": 4.5},
    ]
    execution_log = tmp_path / "execution.log"
    with execution_log.open("w", encoding="utf-8") as handle:
        handle.write("ordinary log line\n")
        handle.write("YIGRAPH_STAGE not-json\n")
        for event in events:
            handle.write(f"2026-01-01 INFO module: YIGRAPH_STAGE {json.dumps(event)}\n")

    output_dir = tmp_path / "summary"
    counts = summarize(execution_log, output_dir)

    assert counts == {
        "events": len(events),
        "requests": 1,
        "operator_metrics": 2,
        "graph_initialization_metrics": 1,
        "stage_aggregates": 8,
    }
    request = _read_csv(output_dir / "request_stage_summary.csv")[0]
    assert request["status"] == "success"
    assert float(request["request_total_s"]) == 4.5
    assert float(request["llm_total_s"]) == 2.0
    assert float(request["llm_inference_s"]) == 1.25
    assert float(request["llm_queue_s"]) == 0.75
    assert float(request["workflow_plan_dag_s"]) == 0.5
    assert float(request["workflow_execute_dag_s"]) == 2.0
    assert float(request["graph_serialize_s"]) == 0.1
    assert float(request["graph_initialize_s"]) == 0.2
    assert float(request["graph_initialize_rpc_s"]) == 0.19
    assert float(request["graph_initialize_service_s"]) == 0.1
    assert float(request["graph_initialize_nonservice_s"]) == 0.09
    assert float(request["graph_decode_s"]) == 0.04
    assert float(request["graph_build_s"]) == 0.05
    assert float(request["graph_info_s"]) == 0.01
    assert float(request["graph_client_to_service_start_s"]) == 0.06
    assert float(request["graph_service_to_client_resume_s"]) == 0.03
    assert int(request["graph_initialize_calls"]) == 1
    assert int(request["graph_initialize_cache_hits"]) == 1
    assert int(request["graph_initialize_cache_misses"]) == 1
    assert float(request["cpu_kernel_wall_s"]) == 0.3
    assert float(request["cpu_kernel_process_s"]) == 0.25
    assert float(request["native_kernel_wall_s"]) == 0.2
    assert float(request["native_admission_wait_s"]) == 0.03
    assert float(request["gpu_kernel_ms"]) == 17.5
    assert float(request["gpu_task_wall_s"]) == 0.4
    assert float(request["mcp_wait_residual_s"]) == 0.0
    assert request["devices"] == "cpu;cuda:0"
    assert request["execution_backends"] == "native_cpu_openmp;torch_pyg_cuda"
    assert request["native_thread_counts"] == "8"
    assert request["native_admission_limits"] == "5"
    assert request["native_admission_resources"] == "cpu"
    assert request["torch_intraop_thread_counts"] == "4"
    assert request["torch_interop_thread_counts"] == "1"
    assert request["cuda_physical_selectors"] == "1"
    assert request["worker_pids"] == "4321"

    metrics = _read_csv(output_dir / "operator_metrics.csv")
    assert [row["algorithm"] for row in metrics] == [
        "pagerank",
        "gcn_node_classification",
    ]
    assert metrics[0]["execution_backend"] == "native_cpu_openmp"
    assert metrics[0]["native_threads"] == "8"
    assert metrics[1]["execution_backend"] == "torch_pyg_cuda"
    init_metrics = _read_csv(output_dir / "graph_initialization_metrics.csv")
    assert len(init_metrics) == 1
    assert init_metrics[0]["engine"] == "networkx"
    assert init_metrics[0]["worker_pid"] == "1234"
    aggregates = _read_csv(output_dir / "stage_aggregate.csv")
    assert "compute.kernel_metrics" not in {row["stage"] for row in aggregates}
    assert not any(float(row["total_s"]) == 999 for row in aggregates)

    event_lines = (output_dir / "stage_events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(event_lines) == len(events)
    assert json.loads(event_lines[0])["stage"] == "request.total"
