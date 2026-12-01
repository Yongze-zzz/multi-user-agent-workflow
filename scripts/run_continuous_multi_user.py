#!/usr/bin/env python3
"""Run one sustained closed-loop YiGraph concurrency level on scaled AMLSim."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import ctypes.util
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.continuous_multi_user_workload import render_query, validate_workload
from scripts.run_natural_language_native_stress import (
    DEFAULT_AMLSIM_BANKC_ROOT,
    DEFAULT_EMBED_SNAPSHOT,
    ResourceSampler,
    dataset_config,
    validate_final_answer,
)
from scripts.summarize_stage_traces import read_stage_events
from scripts.workload_benchmark_common import install_execution_logging, percentile


REQUEST_FIELDS = (
    "run_id",
    "N",
    "client_slot_id",
    "session_id",
    "template_id",
    "user_type",
    "turn_id",
    "request_id",
    "submit_timestamp_ns",
    "end_timestamp_ns",
    "submit_utc",
    "end_utc",
    "submit_elapsed_s",
    "end_elapsed_s",
    "submit_in_measurement",
    "complete_in_measurement",
    "latency_s",
    "status",
    "error_type",
    "error",
    "retry_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "expected_algorithms",
    "actual_tool_calls",
    "actual_backends",
    "tool_call_count",
    "result_reused",
    "plan_matches_expected",
    "dag_plan",
    "user_text",
    "context_chars",
    "answer_chars",
    "result_preview",
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _reported_users(args: argparse.Namespace) -> int:
    return int(args.reported_users or args.users)


def _cuda_reported_sm_count() -> int | None:
    """Return the SM count visible to this CUDA/MPS client, if available."""

    candidates = [
        ctypes.util.find_library("cudart"),
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda-12.1/targets/x86_64-linux/lib/libcudart.so",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            runtime = ctypes.CDLL(candidate)
            value = ctypes.c_int()
            # cudaDevAttrMultiProcessorCount is enum value 16 in the CUDA API.
            status = runtime.cudaDeviceGetAttribute(ctypes.byref(value), 16, 0)
            if status == 0 and value.value > 0:
                return int(value.value)
        except (OSError, AttributeError):
            continue
    return None


async def _wait_for_external_gate(args: argparse.Namespace, output_dir: Path) -> None:
    """Publish post-warmup readiness and wait for a suite-level start gate."""

    if args.external_ready_file is None and args.external_start_gate_file is None:
        return
    if args.external_ready_file is None or args.external_start_gate_file is None:
        raise ValueError("external ready and start-gate files must be configured together")

    ready_file = args.external_ready_file.resolve()
    gate_file = args.external_start_gate_file.resolve()
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": args.run_id,
        "resource_group_id": args.resource_group_id,
        "reported_users": _reported_users(args),
        "local_users": args.users,
        "pid": os.getpid(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
        "cuda_mps_active_thread_percentage": os.getenv(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""
        ),
        "cuda_mps_pipe_directory": os.getenv("CUDA_MPS_PIPE_DIRECTORY", ""),
        "cuda_reported_sm_count": _cuda_reported_sm_count(),
        "ollama_port": args.ollama_port,
        "ollama_num_gpu": args.ollama_num_gpu,
        "graph_process_output": str(output_dir),
        "ready_timestamp_ns": time.time_ns(),
    }
    temporary = ready_file.with_suffix(ready_file.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(ready_file)

    deadline = time.monotonic() + args.external_gate_timeout
    while not gate_file.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"external start gate timed out: {gate_file}")
        await asyncio.sleep(0.1)


def _validation_run_timeout_s(
    *,
    requests_per_client: int,
    request_timeout_s: float,
    shutdown_grace_s: float = 30.0,
) -> float:
    """Bound a fixed-count validation without truncating sequential clients.

    Each client is closed-loop and can have only one request in flight.  The
    slowest possible client therefore needs one request timeout for every
    requested turn.  Reusing ``tracking_timeout`` here used to cancel a valid
    N=1 reference run after 900 seconds even though every individual request
    still respected its own 900-second bound.
    """
    if requests_per_client < 1:
        raise ValueError("requests_per_client must be positive")
    if request_timeout_s <= 0:
        raise ValueError("request_timeout_s must be positive")
    return requests_per_client * request_timeout_s + shutdown_grace_s


def _utc_from_ns(timestamp_ns: int) -> str:
    return datetime.fromtimestamp(timestamp_ns / 1e9, timezone.utc).isoformat()


def _safe_callback_event(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {
        "type": "workflow_step",
        "step_id": getattr(value, "step_id", None),
        "question": getattr(value, "question", None),
        "task_type": str(getattr(value, "task_type", "")),
        "algorithm": getattr(value, "graph_algorithm", None),
        "status": getattr(value, "status", None),
        "error": getattr(value, "error", None),
    }


def _result_parts(result: Any) -> tuple[str, Any]:
    if isinstance(result, dict) and "analysis_result" in result:
        return validate_final_answer(result["analysis_result"]), result.get("dag_info")
    return validate_final_answer(result), None


def _write_requests(output_dir: Path, records: list[dict[str, Any]]) -> None:
    with (output_dir / "requests.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with (output_dir / "requests.json").open("w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    with (output_dir / "responses.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    {
                        "request_id": record["request_id"],
                        "session_id": record["session_id"],
                        "turn_id": record["turn_id"],
                        "user_text": record["user_text"],
                        "contextual_query": record.pop("_contextual_query", ""),
                        "answer": record.pop("_answer", ""),
                        "callback_events": record.pop("_callback_events", []),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _attach_observed_work(records: list[dict[str, Any]], execution_log: Path) -> None:
    by_request: dict[str, list[dict[str, Any]]] = {}
    for event in read_stage_events(execution_log):
        request_id = str(event.get("request_id") or "")
        if request_id:
            by_request.setdefault(request_id, []).append(event)
    for record in records:
        events = by_request.get(str(record["request_id"]), [])
        operator_events = [
            event
            for event in events
            if event.get("event") == "metric"
            and event.get("stage") == "compute.kernel_metrics"
        ]
        algorithms = [
            str(event.get("algorithm"))
            for event in operator_events
            if event.get("algorithm")
        ]
        backends = [
            str(event.get("execution_backend"))
            for event in operator_events
            if event.get("execution_backend")
        ]
        usage = [
            event
            for event in events
            if event.get("event") == "metric" and event.get("stage") == "llm.usage"
        ]
        record["prompt_tokens"] = sum(int(event.get("prompt_tokens") or 0) for event in usage)
        record["completion_tokens"] = sum(
            int(event.get("completion_tokens") or 0) for event in usage
        )
        record["total_tokens"] = record["prompt_tokens"] + record["completion_tokens"]
        record["actual_tool_calls"] = json.dumps(algorithms, ensure_ascii=False)
        record["actual_backends"] = json.dumps(backends, ensure_ascii=False)
        record["tool_call_count"] = len(algorithms)
        expected = json.loads(record["expected_algorithms"])
        record["plan_matches_expected"] = sorted(algorithms) == sorted(expected)
        record["result_reused"] = bool(record["turn_id"] > 1 and not algorithms)
        if record["status"] == "success" and not record["plan_matches_expected"]:
            record["status"] = "plan_drift"
            record["error_type"] = "PlanDrift"
            record["error"] = f"expected {expected}, observed {algorithms}"


def _aggregate_summary(
    *,
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    graph_metadata: dict[str, Any],
    t0_ns: int,
    t1_ns: int,
    experiment_started_ns: int,
    pre_measurement_successes_by_client: list[int],
) -> dict[str, Any]:
    successful_completion_window = [
        record
        for record in records
        if record["complete_in_measurement"] and record["status"] == "success"
    ]
    latency_population = [record for record in records if record["submit_in_measurement"]]
    successful_latency_population = [
        record for record in latency_population if record["status"] == "success"
    ]
    latencies = [float(record["latency_s"]) for record in successful_latency_population]
    type_turn: dict[str, dict[str, int]] = {}
    for record in records:
        if not record["submit_in_measurement"]:
            continue
        key = f"{record['user_type']}.turn{record['turn_id']}"
        bucket = type_turn.setdefault(key, {"submitted": 0, "successful": 0, "failed": 0})
        bucket["submitted"] += 1
        if record["status"] == "success":
            bucket["successful"] += 1
        else:
            bucket["failed"] += 1
    throughput_rps = len(successful_completion_window) / args.measurement_seconds
    return {
        "run_id": args.run_id,
        "N": _reported_users(args),
        "measurement_seconds": args.measurement_seconds,
        "measurement_start_timestamp_ns": t0_ns,
        "measurement_end_timestamp_ns": t1_ns,
        "measurement_start_elapsed_s": (t0_ns - experiment_started_ns) / 1e9,
        "measurement_end_elapsed_s": (t1_ns - experiment_started_ns) / 1e9,
        "throughput_successful_completions": len(successful_completion_window),
        "throughput_req_s": throughput_rps,
        "throughput_req_min": throughput_rps * 60.0,
        "latency_submitted_population": len(latency_population),
        "latency_successful_population": len(successful_latency_population),
        "latency_failed_population": len(latency_population) - len(successful_latency_population),
        "latency_success_rate": (
            len(successful_latency_population) / len(latency_population)
            if latency_population
            else None
        ),
        "latency_mean_s": statistics.mean(latencies) if latencies else None,
        "latency_stdev_s": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "plan_drift_count": sum(
            record["status"] == "plan_drift" for record in latency_population
        ),
        "token_totals": {
            "prompt": sum(int(record["prompt_tokens"]) for record in latency_population),
            "completion": sum(
                int(record["completion_tokens"]) for record in latency_population
            ),
        },
        "type_turn_counts": type_turn,
        "all_record_count": len(records),
        "pre_measurement_readiness": {
            "minimum_seconds": args.pre_measurement_seconds,
            "minimum_successes_per_client": (
                args.pre_measurement_min_successes_per_client
            ),
            "readiness_timeout_s": args.pre_measurement_readiness_timeout,
            "successes_by_client_at_end": pre_measurement_successes_by_client,
            "satisfied": (
                args.validation_requests_per_client > 0
                or all(
                    count >= args.pre_measurement_min_successes_per_client
                    for count in pre_measurement_successes_by_client
                )
            ),
        },
        "graph": graph_metadata,
        "configuration": {
            "cpu_budget_physical_cores": args.cpu_budget,
            "cpu_workers": args.cpu_workers,
            "threads_per_cpu_job": args.threads,
            "mcp_cpu_workers": args.cpu_workers,
            "gpu_workers": args.gpu_workers,
            "llm_max_concurrency": args.llm_max_concurrency,
            "native_mode": args.native_mode,
            "pagerank_device": args.pagerank_device,
            "betweenness_device": args.betweenness_device,
            "result_mode": "topk",
            "top_k": args.top_k,
            "betweenness_k": args.betweenness_k,
            "model": args.model,
            "ollama_port": args.ollama_port,
            "ollama_num_gpu": args.ollama_num_gpu,
            "planner_num_predict": args.planner_num_predict,
            "history_num_predict": args.history_num_predict,
            "final_answer_num_predict": args.final_answer_num_predict,
            "ollama_thinking": args.ollama_thinking,
            "dag_concurrency": args.dag_concurrency,
            "heterogeneous_scheduler": args.hetero_scheduler,
            "gust_enabled": args.gust,
            "graph_physical_gpu": args.graph_physical_gpu,
            "llm_physical_gpu": args.llm_physical_gpu,
            "graph_vram_budget_gb": args.graph_vram_budget_gb,
            "graph_snapshot_dir": (
                str(args.graph_snapshot_dir.resolve())
                if args.graph_snapshot_dir is not None
                else None
            ),
            "networkx_transport": args.networkx_transport,
            "session_start_index": args.session_start_index,
            "resource_group_id": args.resource_group_id,
            "client_slot_id_offset": args.client_slot_id_offset,
            "reported_users": _reported_users(args),
            "cuda_mps_active_thread_percentage": os.getenv(
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", ""
            ),
            "cuda_mps_pipe_directory": os.getenv(
                "CUDA_MPS_PIPE_DIRECTORY", ""
            ),
            "cuda_reported_sm_count": _cuda_reported_sm_count(),
            "process_cpu_affinity": sorted(os.sched_getaffinity(0)),
        },
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from aag.config.engine_config import load_config_from_yaml
    from aag.engine.aag_engine import AAGEngine
    from aag.scheduling import reset_scheduling_state
    from aag.utils.graph_conversion import flatten_graph
    from aag.utils.stage_tracing import bind_trace_context, log_stage_event, stage_timer
    from scripts.amlsim_scaled_topology import build_scaled_amlsim_graph
    import logging

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    graph_snapshot_dir = (
        args.graph_snapshot_dir.expanduser().resolve()
        if args.graph_snapshot_dir is not None
        else None
    )
    if graph_snapshot_dir is not None:
        graph_snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    execution_log = install_execution_logging(output_dir / "execution.log")
    logger = logging.getLogger("yigraph.continuous_multi_user")
    workload = json.loads(args.workload.read_text(encoding="utf-8"))
    validate_workload(workload)
    (output_dir / "workload.json").write_text(
        json.dumps(workload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    os.environ.update(
        {
            "YIGRAPH_NATIVE_CPU_THREADS": str(args.threads),
            "YIGRAPH_NATIVE_MAX_CONCURRENT_OPS": str(args.cpu_workers),
            "YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS": str(args.gpu_workers),
            "YIGRAPH_MCP_CPU_EXECUTOR_WORKERS": str(args.cpu_workers),
            "YIGRAPH_MCP_GPU_EXECUTOR_WORKERS": str(args.gpu_workers),
            "YIGRAPH_LLM_MAX_CONCURRENCY": str(args.llm_max_concurrency),
            "YIGRAPH_NATIVE_EXECUTION": args.native_mode,
            "YIGRAPH_FIXED_PAGERANK_DEVICE": args.pagerank_device,
            "YIGRAPH_FIXED_BETWEENNESS_CENTRALITY_DEVICE": (
                args.betweenness_device
            ),
            "YIGRAPH_FROZEN_PAGERANK_PARAMETERS_JSON": json.dumps(
                {
                    "alpha": 0.85,
                    "max_iter": 100,
                    "tol": 1.0e-6,
                    "weight": None,
                },
                sort_keys=True,
            ),
            "YIGRAPH_FROZEN_BETWEENNESS_CENTRALITY_PARAMETERS_JSON": json.dumps(
                {
                    "k": args.betweenness_k,
                    "normalized": True,
                    "weight": None,
                    "endpoints": False,
                    "seed": args.seed,
                },
                sort_keys=True,
            ),
            "YIGRAPH_NATIVE_RESULT_MODE": "topk",
            "YIGRAPH_NATIVE_ASSUME_IMMUTABLE_GRAPH": "1",
            "YIGRAPH_PLANNER_NUM_PREDICT": str(args.planner_num_predict),
            "YIGRAPH_HISTORY_NUM_PREDICT": str(args.history_num_predict),
            "YIGRAPH_FINAL_ANSWER_NUM_PREDICT": str(args.final_answer_num_predict),
            "OMP_WAIT_POLICY": "PASSIVE",
            "OMP_PROC_BIND": "close" if args.omp_proc_bind else "false",
            "OMP_PLACES": "cores" if args.omp_proc_bind else "threads",
            "OMP_DYNAMIC": "FALSE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "YIGRAPH_HETERO_SCHEDULER": args.hetero_scheduler,
            "YIGRAPH_GUST_ENABLED": "1" if args.gust else "0",
            "YIGRAPH_GRAPH_PHYSICAL_GPU": args.graph_physical_gpu,
            "YIGRAPH_LLM_PHYSICAL_GPU": args.llm_physical_gpu,
            "YIGRAPH_GRAPH_VRAM_BUDGET_GB": str(args.graph_vram_budget_gb),
            "YIGRAPH_NETWORKX_TRANSPORT": args.networkx_transport,
            "YIGRAPH_SCHEDULER_DECISION_LOG": str(
                output_dir / "scheduler_decisions.jsonl"
            ),
        }
    )
    if graph_snapshot_dir is not None:
        os.environ["YIGRAPH_GRAPH_SNAPSHOT_ROOT"] = str(
            graph_snapshot_dir.parent
        )
    else:
        os.environ.pop("YIGRAPH_GRAPH_SNAPSHOT_ROOT", None)

    experiment_started = time.monotonic()
    experiment_started_ns = time.time_ns()
    sampler = ResourceSampler(
        output_dir / "resource_samples.csv",
        args.sample_interval,
        args.gpu_index,
    )
    sampler.start()
    engine: AAGEngine | None = None
    records: list[dict[str, Any]] = []
    graph_metadata: dict[str, Any] = {}
    t0_ns = t1_ns = 0
    try:
        config = load_config_from_yaml(str(PROJECT_ROOT / "config/engine_config.yaml"))
        config.reasoner.llm.provider = "ollama"
        config.reasoner.llm.ollama.update(
            {
                "model_name": args.model,
                "embed_model_name": str(args.embed_model.resolve()),
                "device": "cpu",
                "port": args.ollama_port,
                "timeout": args.request_timeout,
                "planner_num_predict": args.planner_num_predict,
                "history_num_predict": args.history_num_predict,
                "final_answer_num_predict": args.final_answer_num_predict,
                "context_window": args.ollama_context_window,
                "thinking": args.ollama_thinking,
            }
        )
        if args.ollama_num_gpu is not None:
            config.reasoner.llm.ollama["num_gpu"] = args.ollama_num_gpu
        config.retrieval.embedding.update(
            {"model_name": str(args.embed_model.resolve()), "device": "cpu"}
        )
        config.retrieval.database.neo4j = {"enabled": False}

        sampler.set_phase("setup.engine")
        with bind_trace_context(
            request_id="setup", trace_id="setup", tenant_id="system", workload="setup"
        ):
            with stage_timer(logger, "experiment.engine_initialize"):
                engine = AAGEngine(config)
            sampler.set_phase("setup.graph_build")
            with stage_timer(logger, "experiment.graph_build"):
                graph, graph_metadata = build_scaled_amlsim_graph(
                    args.amlsim_accounts,
                    args.amlsim_transactions,
                    scale_factor=args.amlsim_scale_factor,
                    degree_multiplier=args.amlsim_degree_multiplier,
                    seed=args.seed,
                    topology_snapshot_dir=graph_snapshot_dir,
                )
                graph_config = dataset_config(
                    len(graph.vertices),
                    len(graph.edges),
                    name=f"amlsim_bankc_scaled_{len(graph.vertices)}",
                    description=(
                        "Scaled AMLSim BankC degree-distribution topology for "
                        "continuous multi-user YiGraph experiments"
                    ),
                )
                scheduler = engine.scheduler
                scheduler.current_dataset_name = graph_config.name
                scheduler.current_dataset = [graph_config]
                scheduler.current_graph_dataset = graph_config
                scheduler.global_graph = graph
                scheduler.dataset_manager.datasets_index[graph_config.name] = {
                    "name": graph_config.name,
                    "type": "graph",
                    "data_path": graph_config.name,
                }
                scheduler.dataset_manager.graph_loader.dataset_schemas[
                    graph_config.name
                ] = [graph_config]
                graph_nodes, graph_edges = flatten_graph(graph.vertices, graph.edges)
                scheduler.data_dependency_resolver.set_global_graph(graph_nodes, graph_edges)

            sampler.set_phase("setup.graph_preload")
            with stage_timer(logger, "experiment.graph_preload"):
                computing = scheduler.computing_engine
                computing.configure_graph_init_policy("preload-global")
                await computing.initialize(required_engines={"networkx"})
                if graph_snapshot_dir is not None:
                    initialize_algorithm = "initialize_graph_from_snapshot"
                    payload = {
                        "snapshot_dir": str(graph_snapshot_dir),
                        "dataset_config": graph_config.to_dict(),
                    }
                else:
                    initialize_algorithm = "initialize_graph"
                    payload = {
                        "vertices": [vertex.to_dict() for vertex in graph.vertices],
                        "edges": [edge.to_dict() for edge in graph.edges],
                        "dataset_config": graph_config.to_dict(),
                    }
                initialized = await computing.ensure_graph_initialized(
                    initialize_algorithm,
                    payload,
                    global_graph=graph,
                    is_global_graph=True,
                )
                if not initialized.get("success", False):
                    raise RuntimeError(f"graph preload failed: {initialized}")
                del payload

        # One real natural-language AAG request warms model, graph formats, and kernels.
        sampler.set_phase("warmup")
        warmup_turn = workload["sessions"][2]["turns"][0]
        warmup_events: list[dict[str, Any]] = []
        warmup_result = await asyncio.wait_for(
            engine.run(
                warmup_turn["text"],
                mode="normal",
                callback=lambda value: warmup_events.append(_safe_callback_event(value)),
                request_id=f"{args.run_id}-warmup",
                trace_id=f"{args.run_id}-warmup",
                tenant_id="warmup",
                workload="continuous_multi_user_warmup",
                dag_concurrency=args.dag_concurrency,
            ),
            timeout=args.request_timeout,
        )
        _result_parts(warmup_result)
        (output_dir / "warmup.json").write_text(
            json.dumps(
                {"turn": warmup_turn, "callback_events": warmup_events},
                ensure_ascii=False,
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )

        # Warm the model, graph representations, and native kernels without
        # donating an unmeasured online probe or cached placement to the
        # formal policy run.  The scheduler singleton is resolved at each
        # graph call, so resetting it here preserves all data/backend caches
        # while making the first formal call round 1 again.  The sharing
        # coordinator has no completed-call history, but resetting it at the
        # same boundary also guarantees that no warmup admission state leaks.
        reset_scheduling_state()
        log_stage_event(
            logger,
            "reset",
            "experiment.policy_state",
            reason="exclude warmup policy state from formal measurement",
            heterogeneous_scheduler=args.hetero_scheduler,
            gust_enabled=args.gust,
        )

        await _wait_for_external_gate(args, output_dir)

        lock = asyncio.Lock()
        session_counter = args.session_start_index
        request_counter = 0
        phase = "pre_measurement"
        measurement_start = measurement_end = None
        measurement_inflight: set[str] = set()
        measurement_empty = asyncio.Event()
        pre_measurement_ready = asyncio.Event()
        pre_measurement_successes_by_client = [0 for _ in range(args.users)]
        force_stop = False

        async def next_session(client_slot_id: int) -> dict[str, Any]:
            nonlocal session_counter
            async with lock:
                sequence = session_counter
                session_counter += 1
            template = workload["sessions"][sequence % len(workload["sessions"])]
            return {
                "session_id": (
                    f"{args.run_id}-slot{args.client_slot_id_offset + client_slot_id}-"
                    f"session{sequence:06d}"
                ),
                "template": template,
                "turn_offset": 0,
                "history": [],
            }

        async def client_loop(client_slot_id: int) -> None:
            nonlocal request_counter, phase, force_stop
            current = await next_session(client_slot_id)
            global_slot_id = args.client_slot_id_offset + client_slot_id
            completed_by_client = 0
            while True:
                async with lock:
                    if force_stop:
                        return
                    if phase == "tracking" and not measurement_inflight:
                        return
                    request_counter += 1
                    sequence = request_counter
                    request_id = (
                        f"{args.run_id}-slot{global_slot_id}-req{sequence:08d}"
                    )
                    submitted = time.monotonic()
                    submitted_ns = time.time_ns()
                    submit_in_measurement = bool(
                        measurement_start is not None
                        and measurement_end is not None
                        and measurement_start <= submitted < measurement_end
                    )
                    if submit_in_measurement:
                        measurement_inflight.add(request_id)

                turn = current["template"]["turns"][current["turn_offset"]]
                contextual_query = render_query(turn["text"], current["history"])
                callback_events: list[dict[str, Any]] = []
                status = "success"
                error_type = error = ""
                answer = ""
                dag_plan: Any = None
                try:
                    result = await asyncio.wait_for(
                        engine.run(
                            contextual_query,
                            mode="normal",
                            callback=lambda value: callback_events.append(
                                _safe_callback_event(value)
                            ),
                            request_id=request_id,
                            trace_id=request_id,
                            tenant_id=f"slot-{global_slot_id}",
                            workload=(
                                f"continuous_{current['template']['user_type']}_"
                                f"turn{turn['turn_id']}"
                            ),
                            dag_concurrency=args.dag_concurrency,
                        ),
                        timeout=args.request_timeout,
                    )
                    answer, dag_plan = _result_parts(result)
                except BaseException as exception:
                    status = "timeout" if isinstance(exception, asyncio.TimeoutError) else "error"
                    error_type = type(exception).__name__
                    error = str(exception)
                    answer = f"[{status}] {error_type}: {error}"
                ended = time.monotonic()
                ended_ns = time.time_ns()
                async with lock:
                    complete_in_measurement = bool(
                        measurement_start is not None
                        and measurement_end is not None
                        and measurement_start <= ended < measurement_end
                    )
                    measurement_inflight.discard(request_id)
                    if phase == "tracking" and not measurement_inflight:
                        measurement_empty.set()

                record = {
                    "run_id": args.run_id,
                    "N": _reported_users(args),
                    "client_slot_id": global_slot_id,
                    "session_id": current["session_id"],
                    "template_id": current["template"]["template_id"],
                    "user_type": current["template"]["user_type"],
                    "turn_id": turn["turn_id"],
                    "request_id": request_id,
                    "submit_timestamp_ns": submitted_ns,
                    "end_timestamp_ns": ended_ns,
                    "submit_utc": _utc_from_ns(submitted_ns),
                    "end_utc": _utc_from_ns(ended_ns),
                    "submit_elapsed_s": submitted - experiment_started,
                    "end_elapsed_s": ended - experiment_started,
                    "submit_in_measurement": submit_in_measurement,
                    "complete_in_measurement": complete_in_measurement,
                    "latency_s": ended - submitted,
                    "status": status,
                    "error_type": error_type,
                    "error": error,
                    "retry_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "expected_algorithms": json.dumps(
                        turn["expected_algorithms"], ensure_ascii=False
                    ),
                    "actual_tool_calls": "[]",
                    "actual_backends": "[]",
                    "tool_call_count": 0,
                    "result_reused": False,
                    "plan_matches_expected": False,
                    "dag_plan": json.dumps(dag_plan, ensure_ascii=False, default=str),
                    "user_text": turn["text"],
                    "context_chars": len(contextual_query),
                    "answer_chars": len(answer),
                    "result_preview": answer[:500],
                    "_contextual_query": contextual_query,
                    "_answer": answer,
                    "_callback_events": callback_events,
                }
                records.append(record)
                completed_by_client += 1

                if status == "success":
                    async with lock:
                        if phase == "pre_measurement":
                            pre_measurement_successes_by_client[client_slot_id] += 1
                            if all(
                                count
                                >= args.pre_measurement_min_successes_per_client
                                for count in pre_measurement_successes_by_client
                            ):
                                pre_measurement_ready.set()

                if status == "success":
                    current["history"].append({"user": turn["text"], "assistant": answer})
                    current["turn_offset"] += 1
                    if current["turn_offset"] == 3:
                        current = await next_session(client_slot_id)
                else:
                    # Do not feed a failed answer into the next dependent turn.
                    current = await next_session(client_slot_id)

                if (
                    args.validation_requests_per_client
                    and completed_by_client >= args.validation_requests_per_client
                ):
                    return

        if args.validation_requests_per_client:
            async with lock:
                measurement_start = time.monotonic()
                measurement_end = float("inf")
                t0_ns = time.time_ns()
                phase = "measurement"
            sampler.set_phase("validation")
            clients = [
                asyncio.create_task(client_loop(slot)) for slot in range(args.users)
            ]
            validation_timeout_s = _validation_run_timeout_s(
                requests_per_client=args.validation_requests_per_client,
                request_timeout_s=args.request_timeout,
            )
            logger.info(
                "fixed-count validation timeout: %.3fs "
                "(%s sequential requests/client x %.3fs/request + grace)",
                validation_timeout_s,
                args.validation_requests_per_client,
                args.request_timeout,
            )
            await asyncio.wait_for(
                asyncio.gather(*clients, return_exceptions=True),
                timeout=validation_timeout_s,
            )
            async with lock:
                measurement_end = time.monotonic()
                t1_ns = time.time_ns()
                phase = "tracking"
                force_stop = True
            args.measurement_seconds = measurement_end - measurement_start
        else:
            sampler.set_phase("pre_measurement")
            clients = [
                asyncio.create_task(client_loop(slot)) for slot in range(args.users)
            ]
            await asyncio.sleep(args.pre_measurement_seconds)
            if args.pre_measurement_min_successes_per_client > 0:
                try:
                    await asyncio.wait_for(
                        pre_measurement_ready.wait(),
                        timeout=args.pre_measurement_readiness_timeout,
                    )
                except asyncio.TimeoutError as exception:
                    async with lock:
                        force_stop = True
                    await asyncio.gather(*clients, return_exceptions=True)
                    raise RuntimeError(
                        "pre-measurement readiness timed out; successes by client: "
                        f"{pre_measurement_successes_by_client}"
                    ) from exception
            async with lock:
                measurement_start = time.monotonic()
                measurement_end = measurement_start + args.measurement_seconds
                t0_ns = time.time_ns()
                phase = "measurement"
            sampler.set_phase("measurement")
            await asyncio.sleep(args.measurement_seconds)
            async with lock:
                phase = "tracking"
                t1_ns = time.time_ns()
                if not measurement_inflight:
                    measurement_empty.set()
            sampler.set_phase("tracking")
            try:
                await asyncio.wait_for(
                    measurement_empty.wait(), timeout=args.tracking_timeout
                )
            except asyncio.TimeoutError:
                logger.error(
                    "tracking timeout with %s requests still active",
                    len(measurement_inflight),
                )
            async with lock:
                force_stop = True
            try:
                await asyncio.wait_for(
                    asyncio.gather(*clients, return_exceptions=True),
                    timeout=args.request_timeout + 30,
                )
            except asyncio.TimeoutError:
                for task in clients:
                    task.cancel()
                await asyncio.gather(*clients, return_exceptions=True)
        sampler.set_phase("shutdown")
    finally:
        if engine is not None:
            await engine.shutdown()
        sampler.stop()

    _attach_observed_work(records, execution_log)
    summary = _aggregate_summary(
        args=args,
        records=records,
        graph_metadata=graph_metadata,
        t0_ns=t0_ns,
        t1_ns=t1_ns,
        experiment_started_ns=experiment_started_ns,
        pre_measurement_successes_by_client=pre_measurement_successes_by_client,
    )
    _write_requests(output_dir, records)
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--users", type=_positive_int, required=True)
    parser.add_argument(
        "--reported-users",
        type=_positive_int,
        default=None,
        help="global active-user count when this process owns one resource group",
    )
    parser.add_argument(
        "--client-slot-id-offset",
        type=int,
        default=0,
        help="global client-slot id assigned to local slot zero",
    )
    parser.add_argument("--resource-group-id", default="global-pool")
    parser.add_argument("--measurement-seconds", type=_positive_float, required=True)
    parser.add_argument(
        "--validation-requests-per-client",
        type=int,
        default=0,
        help="nonzero runs a finite validation instead of a sustained window",
    )
    parser.add_argument("--pre-measurement-seconds", type=_positive_float, default=10.0)
    parser.add_argument(
        "--pre-measurement-min-successes-per-client",
        type=int,
        default=1,
        help=(
            "after the minimum warm-up time, require this many successful requests "
            "from every client slot before opening the measurement window"
        ),
    )
    parser.add_argument(
        "--pre-measurement-readiness-timeout",
        type=_positive_float,
        default=900.0,
    )
    parser.add_argument("--tracking-timeout", type=_positive_float, default=960.0)
    parser.add_argument("--request-timeout", type=_positive_float, default=900.0)
    parser.add_argument("--cpu-budget", type=_positive_int, default=32)
    parser.add_argument("--cpu-workers", type=_positive_int, required=True)
    parser.add_argument("--threads", type=_positive_int, required=True)
    parser.add_argument("--gpu-workers", type=_positive_int, default=1)
    parser.add_argument("--llm-max-concurrency", type=_positive_int, default=2)
    parser.add_argument("--dag-concurrency", type=_positive_int, default=2)
    parser.add_argument("--native-mode", choices=("auto", "cpu", "cuda"), required=True)
    parser.add_argument(
        "--pagerank-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=(
            "fixed PageRank placement; non-auto bypasses Agentic device "
            "selection for this operator"
        ),
    )
    parser.add_argument(
        "--betweenness-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help=(
            "fixed sampled-BC placement; non-auto bypasses Agentic device "
            "selection for this operator"
        ),
    )
    parser.add_argument(
        "--hetero-scheduler",
        choices=("off", "agentic"),
        default="off",
        help="online per-ready-operator CPU/CUDA placement policy",
    )
    parser.add_argument(
        "--gust", action=argparse.BooleanOptionalAction, default=False,
        help="enable request/operator-level GUST-inspired GPU co-admission",
    )
    parser.add_argument("--graph-physical-gpu", default="")
    parser.add_argument("--llm-physical-gpu", default="")
    parser.add_argument(
        "--graph-vram-budget-gb",
        type=_positive_float,
        default=10.0,
        help="maximum graph-operator VRAM budget on the selected physical GPU",
    )
    parser.add_argument(
        "--session-start-index", type=int, default=0,
        help="first frozen workload template index (used for paired exclusive runs)",
    )
    parser.add_argument("--top-k", type=_positive_int, default=10)
    parser.add_argument("--betweenness-k", type=_positive_int, default=512)
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--ollama-port", type=_positive_int, default=11437)
    parser.add_argument(
        "--ollama-num-gpu",
        type=_nonnegative_int,
        default=None,
        help="explicit Ollama GPU layer count; omitted lets Ollama choose",
    )
    parser.add_argument("--ollama-context-window", type=_positive_int, default=32768)
    parser.add_argument(
        "--ollama-thinking", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--planner-num-predict", type=_positive_int, default=7000)
    parser.add_argument("--history-num-predict", type=_positive_int, default=4096)
    parser.add_argument("--final-answer-num-predict", type=_positive_int, default=512)
    parser.add_argument("--embed-model", type=Path, default=DEFAULT_EMBED_SNAPSHOT)
    parser.add_argument(
        "--amlsim-accounts", type=Path, default=DEFAULT_AMLSIM_BANKC_ROOT / "accounts.csv"
    )
    parser.add_argument(
        "--amlsim-transactions",
        type=Path,
        default=DEFAULT_AMLSIM_BANKC_ROOT / "transactions.csv",
    )
    parser.add_argument("--amlsim-scale-factor", type=_positive_int, default=100)
    parser.add_argument("--amlsim-degree-multiplier", type=_positive_int, default=2)
    parser.add_argument("--sample-interval", type=_positive_float, default=0.5)
    parser.add_argument("--gpu-index", type=int, default=-1)
    parser.add_argument(
        "--omp-proc-bind",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="bind the OpenMP team inside the process cpuset",
    )
    parser.add_argument("--external-ready-file", type=Path, default=None)
    parser.add_argument("--external-start-gate-file", type=Path, default=None)
    parser.add_argument(
        "--external-gate-timeout", type=_positive_float, default=3600.0
    )
    parser.add_argument(
        "--networkx-transport",
        choices=("stdio", "inprocess"),
        default="stdio",
        help="tool transport; inprocess retains the native CPU/GPU executors",
    )
    parser.add_argument(
        "--graph-snapshot-dir",
        type=Path,
        default=None,
        help=(
            "optional shared compact indexed-edge snapshot; avoids sending the "
            "full graph as a JSON MCP argument"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.validation_requests_per_client < 0:
        raise SystemExit("validation_requests_per_client cannot be negative")
    if args.cpu_workers * args.threads > args.cpu_budget:
        raise SystemExit("cpu_workers * threads exceeds cpu_budget")
    if not args.embed_model.is_dir():
        raise SystemExit(f"embedding model not found: {args.embed_model}")
    if not args.workload.is_file():
        raise SystemExit(f"workload not found: {args.workload}")
    asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
