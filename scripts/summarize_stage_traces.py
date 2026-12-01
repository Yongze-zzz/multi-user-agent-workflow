#!/usr/bin/env python3
"""Summarize structured YiGraph stage events from an execution log.

The benchmark tracer writes one JSON object after the ``YIGRAPH_STAGE``
marker.  This script deliberately treats only ``event=end`` records as stage
durations.  In particular, ``event=metric`` records are exported separately
and are never added to wall-clock stage totals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple


STAGE_MARKER = "YIGRAPH_STAGE "

REQUEST_SUMMARY_FIELDS = (
    "request_id",
    "trace_id",
    "tenant_id",
    "workload",
    "status",
    "request_total_s",
    "llm_total_s",
    "llm_inference_s",
    "llm_queue_s",
    "workflow_plan_dag_s",
    "workflow_execute_dag_s",
    "graph_serialize_s",
    "graph_initialize_s",
    "graph_initialize_rpc_s",
    "graph_initialize_service_s",
    "graph_initialize_nonservice_s",
    "graph_decode_s",
    "graph_build_s",
    "graph_info_s",
    "graph_client_to_service_start_s",
    "graph_service_to_client_resume_s",
    "graph_initialize_calls",
    "graph_initialize_cache_hits",
    "graph_initialize_cache_misses",
    "compute_tool_call_s",
    "mcp_wait_s",
    "mcp_wait_residual_s",
    "cpu_kernel_wall_s",
    "cpu_kernel_process_s",
    "native_kernel_wall_s",
    "native_service_wall_s",
    "native_admission_wait_s",
    "mcp_executor_queue_wait_s",
    "gpu_kernel_ms",
    "gpu_result_d2h_ms",
    "gpu_result_d2h_bytes",
    "gpu_task_wall_s",
    "native_topk_selection_wall_s",
    "native_result_conversion_wall_s",
    "result_python_serialize_wall_s",
    "json_encode_wall_s",
    "json_response_bytes",
    "client_json_parse_wall_s",
    "mcp_response_bytes",
    "mcp_round_trip_s",
    "rpc_outbound_dispatch_residual_s",
    "rpc_inbound_protocol_residual_s",
    "python_postprocess_wall_s",
    "execution_backends",
    "native_thread_counts",
    "native_admission_limits",
    "native_admission_resources",
    "mcp_executor_limits",
    "mcp_executor_resources",
    "torch_intraop_thread_counts",
    "torch_interop_thread_counts",
    "devices",
    "cuda_physical_selectors",
    "worker_pids",
    "event_count",
)

OPERATOR_METRIC_FIELDS = (
    "timestamp_ns",
    "request_id",
    "trace_id",
    "tenant_id",
    "workload",
    "step_id",
    "algorithm",
    "tool",
    "device",
    "cpu_kernel_wall_s",
    "cpu_kernel_process_s",
    "execution_backend",
    "native_operator",
    "native_threads",
    "native_kernel_wall_s",
    "native_service_wall_s",
    "native_score_finalize_wall_s",
    "native_execution_started_ns",
    "native_execution_ended_ns",
    "native_graph_conversion_wall_s",
    "native_graph_cache_hit",
    "native_build_wall_s",
    "native_admission_wait_s",
    "native_admission_limit",
    "native_admission_resource",
    "mcp_executor_resource",
    "mcp_executor_queue_wait_s",
    "mcp_executor_limit",
    "mcp_executor_worker_thread",
    "native_library",
    "native_iterations",
    "torch_intraop_threads",
    "torch_interop_threads",
    "gpu_kernel_ms",
    "gpu_result_d2h_ms",
    "gpu_result_d2h_bytes",
    "gpu_result_d2h_reduced",
    "task_wall_s",
    "host_process_s",
    "gpu_timing_scope",
    "native_result_mode_requested",
    "native_result_mode_effective",
    "native_result_fallback_reason",
    "native_full_result_items",
    "native_returned_items",
    "native_result_conversion_items",
    "native_result_conversion_wall_s",
    "native_topk_k",
    "native_topk_selection_wall_s",
    "native_topk_location",
    "native_topk_operation_count",
    "native_graph_algorithm_call_count",
    "native_nonfinite_count",
    "result_serialization_items",
    "result_python_serialize_wall_s",
    "response_model_wall_s",
    "server_service_started_ns",
    "server_service_ended_ns",
    "server_pre_encode_wall_s",
    "json_encode_wall_s",
    "json_response_bytes",
    "client_json_parse_wall_s",
    "mcp_response_bytes",
    "mcp_round_trip_s",
    "client_to_service_start_s",
    "service_to_client_return_s",
    "rpc_outbound_dispatch_residual_s",
    "rpc_inbound_protocol_residual_s",
    "peak_memory_bytes",
    "peak_memory_scope",
    "worker_pid",
    "cuda_visible_devices",
    "cuda_logical_index",
    "cuda_device_name",
    "cuda_device_uuid",
    "cuda_physical_selector",
)

GRAPH_INITIALIZATION_METRIC_FIELDS = (
    "timestamp_ns",
    "request_id",
    "trace_id",
    "tenant_id",
    "workload",
    "step_id",
    "engine",
    "tool",
    "worker_pid",
    "vertex_count",
    "edge_count",
    "graph_decode_wall_s",
    "graph_build_wall_s",
    "graph_info_wall_s",
    "graph_initialize_service_wall_s",
    "client_to_service_start_s",
    "service_to_client_resume_s",
    "mcp_round_trip_s",
    "server_service_started_ns",
    "server_service_ended_ns",
)

STAGE_AGGREGATE_FIELDS = (
    "workload",
    "stage",
    "count",
    "request_count",
    "total_s",
    "mean_s",
    "min_s",
    "p50_s",
    "p95_s",
    "max_s",
)


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value: float) -> float:
    return round(value, 6)


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return a linearly interpolated percentile for an already sorted list."""
    if not values:
        raise ValueError("percentile requires at least one value")
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def read_stage_events(execution_log: Path) -> List[Dict[str, Any]]:
    """Extract valid one-line stage JSON objects, preserving log order."""
    decoder = json.JSONDecoder()
    events: List[Dict[str, Any]] = []
    with execution_log.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            marker_index = line.find(STAGE_MARKER)
            if marker_index < 0:
                continue
            payload_text = line[marker_index + len(STAGE_MARKER):].lstrip()
            try:
                payload, _ = decoder.raw_decode(payload_text)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                events.append(payload)
    return events


def _sum_end_stage(events: Iterable[Mapping[str, Any]], stage: str) -> float:
    total = 0.0
    for event in events:
        if event.get("event") != "end" or event.get("stage") != stage:
            continue
        duration = _as_float(event.get("wall_s"))
        if duration is not None:
            total += duration
    return total


def _sum_end_stage_tool(
    events: Iterable[Mapping[str, Any]], stage: str, tool: str
) -> float:
    total = 0.0
    for event in events:
        if (
            event.get("event") != "end"
            or event.get("stage") != stage
            or event.get("tool") != tool
        ):
            continue
        duration = _as_float(event.get("wall_s"))
        if duration is not None:
            total += duration
    return total


def _joined_values(events: Iterable[Mapping[str, Any]], field: str) -> str:
    values = {
        str(event[field])
        for event in events
        if field in event and event[field] not in (None, "")
    }
    return ";".join(sorted(values))


def build_request_summaries(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: MutableMapping[str, List[Mapping[str, Any]]] = defaultdict(list)
    for event in events:
        request_id = event.get("request_id")
        if request_id not in (None, ""):
            grouped[str(request_id)].append(event)

    rows: List[Dict[str, Any]] = []
    for request_id, request_events in grouped.items():
        first = request_events[0]
        metrics = [
            event
            for event in request_events
            if event.get("event") == "metric"
            and event.get("stage") == "compute.kernel_metrics"
        ]
        initialization_metrics = [
            event
            for event in request_events
            if event.get("event") == "metric"
            and event.get("stage") == "graph.initialize_service_metrics"
        ]
        initialization_cache_metrics = [
            event
            for event in request_events
            if event.get("event") == "metric"
            and event.get("stage") == "graph.initialize_cache"
        ]
        result_postprocess_metrics = [
            event
            for event in request_events
            if event.get("event") == "metric"
            and event.get("stage") == "compute.result_postprocess_metrics"
        ]
        llm_queue = _sum_end_stage(request_events, "llm.queue")
        llm_inference = sum(
            duration
            for event in request_events
            if event.get("event") == "end"
            and str(event.get("stage", "")).startswith("llm.")
            and event.get("stage") != "llm.queue"
            and (duration := _as_float(event.get("wall_s"))) is not None
        )
        llm_total = llm_inference + llm_queue
        request_terminal = [
            event
            for event in request_events
            if event.get("stage") == "request.total"
            and event.get("event") in {"end", "error"}
        ]
        status = "unknown"
        if any(event.get("event") == "error" for event in request_terminal):
            status = "error"
        elif any(event.get("event") == "end" for event in request_terminal):
            status = "success"

        def metric_sum(field: str) -> float:
            return sum(
                value
                for event in metrics
                if (value := _as_float(event.get(field))) is not None
            )

        def initialization_metric_sum(field: str) -> float:
            return sum(
                value
                for event in initialization_metrics
                if (value := _as_float(event.get(field))) is not None
            )

        graph_initialize_rpc_s = _sum_end_stage_tool(
            request_events, "mcp.wait", "run_initialize_graph"
        )
        graph_initialize_service_s = initialization_metric_sum(
            "graph_initialize_service_wall_s"
        )
        mcp_wait_s = _sum_end_stage(request_events, "mcp.wait")
        cpu_kernel_wall_s = metric_sum("cpu_kernel_wall_s")
        gpu_task_wall_s = metric_sum("task_wall_s")

        placement_events = list(metrics) + [
            event
            for event in request_events
            if event.get("stage") == "compute.device"
        ]
        rows.append(
            {
                "request_id": request_id,
                "trace_id": first.get("trace_id", ""),
                "tenant_id": first.get("tenant_id", ""),
                "workload": first.get("workload", ""),
                "status": status,
                "request_total_s": _rounded(_sum_end_stage(request_events, "request.total")),
                "llm_total_s": _rounded(llm_total),
                "llm_inference_s": _rounded(llm_inference),
                "llm_queue_s": _rounded(llm_queue),
                "workflow_plan_dag_s": _rounded(_sum_end_stage(request_events, "workflow.plan_dag")),
                "workflow_execute_dag_s": _rounded(_sum_end_stage(request_events, "workflow.execute_dag")),
                "graph_serialize_s": _rounded(_sum_end_stage(request_events, "graph.serialize")),
                "graph_initialize_s": _rounded(_sum_end_stage(request_events, "graph.initialize")),
                "graph_initialize_rpc_s": _rounded(graph_initialize_rpc_s),
                "graph_initialize_service_s": _rounded(graph_initialize_service_s),
                # This is deliberately named nonservice rather than queue time:
                # it also contains client/server JSON encoding and stdio transport.
                "graph_initialize_nonservice_s": _rounded(
                    max(0.0, graph_initialize_rpc_s - graph_initialize_service_s)
                ),
                "graph_decode_s": _rounded(
                    initialization_metric_sum("graph_decode_wall_s")
                ),
                "graph_build_s": _rounded(
                    initialization_metric_sum("graph_build_wall_s")
                ),
                "graph_info_s": _rounded(
                    initialization_metric_sum("graph_info_wall_s")
                ),
                "graph_client_to_service_start_s": _rounded(
                    initialization_metric_sum("client_to_service_start_s")
                ),
                "graph_service_to_client_resume_s": _rounded(
                    initialization_metric_sum("service_to_client_resume_s")
                ),
                "graph_initialize_calls": len(initialization_metrics),
                "graph_initialize_cache_hits": sum(
                    event.get("cache_hit") is True
                    for event in initialization_cache_metrics
                ),
                "graph_initialize_cache_misses": sum(
                    event.get("cache_hit") is False
                    for event in initialization_cache_metrics
                ),
                "compute_tool_call_s": _rounded(_sum_end_stage(request_events, "compute.tool_call")),
                "mcp_wait_s": _rounded(mcp_wait_s),
                # This residual is deliberately not called protocol overhead:
                # it can include queueing behind another request on the same
                # MCP worker as well as encoding, transport, and dispatch.
                "mcp_wait_residual_s": _rounded(
                    max(0.0, mcp_wait_s - cpu_kernel_wall_s - gpu_task_wall_s)
                ),
                "cpu_kernel_wall_s": _rounded(cpu_kernel_wall_s),
                "cpu_kernel_process_s": _rounded(metric_sum("cpu_kernel_process_s")),
                "native_kernel_wall_s": _rounded(metric_sum("native_kernel_wall_s")),
                "native_service_wall_s": _rounded(
                    metric_sum("native_service_wall_s")
                ),
                "native_admission_wait_s": _rounded(
                    metric_sum("native_admission_wait_s")
                ),
                "mcp_executor_queue_wait_s": _rounded(
                    metric_sum("mcp_executor_queue_wait_s")
                ),
                "gpu_kernel_ms": round(metric_sum("gpu_kernel_ms"), 3),
                "gpu_result_d2h_ms": round(
                    metric_sum("gpu_result_d2h_ms"), 3
                ),
                "gpu_result_d2h_bytes": int(
                    metric_sum("gpu_result_d2h_bytes")
                ),
                "gpu_task_wall_s": _rounded(gpu_task_wall_s),
                "native_topk_selection_wall_s": _rounded(
                    metric_sum("native_topk_selection_wall_s")
                ),
                "native_result_conversion_wall_s": _rounded(
                    metric_sum("native_result_conversion_wall_s")
                ),
                "result_python_serialize_wall_s": _rounded(
                    metric_sum("result_python_serialize_wall_s")
                ),
                "json_encode_wall_s": _rounded(metric_sum("json_encode_wall_s")),
                "json_response_bytes": int(metric_sum("json_response_bytes")),
                "client_json_parse_wall_s": _rounded(
                    metric_sum("client_json_parse_wall_s")
                ),
                "mcp_response_bytes": int(metric_sum("mcp_response_bytes")),
                "mcp_round_trip_s": _rounded(metric_sum("mcp_round_trip_s")),
                "rpc_outbound_dispatch_residual_s": _rounded(
                    metric_sum("rpc_outbound_dispatch_residual_s")
                ),
                "rpc_inbound_protocol_residual_s": _rounded(
                    metric_sum("rpc_inbound_protocol_residual_s")
                ),
                "python_postprocess_wall_s": _rounded(
                    sum(
                        _as_float(event.get("python_postprocess_wall_s")) or 0.0
                        for event in result_postprocess_metrics
                    )
                ),
                "execution_backends": _joined_values(
                    placement_events, "execution_backend"
                ),
                "native_thread_counts": _joined_values(
                    placement_events, "native_threads"
                ),
                "native_admission_limits": _joined_values(
                    placement_events, "native_admission_limit"
                ),
                "native_admission_resources": _joined_values(
                    placement_events, "native_admission_resource"
                ),
                "mcp_executor_limits": _joined_values(
                    placement_events, "mcp_executor_limit"
                ),
                "mcp_executor_resources": _joined_values(
                    placement_events, "mcp_executor_resource"
                ),
                "torch_intraop_thread_counts": _joined_values(
                    placement_events, "torch_intraop_threads"
                ),
                "torch_interop_thread_counts": _joined_values(
                    placement_events, "torch_interop_threads"
                ),
                "devices": _joined_values(placement_events, "device"),
                "cuda_physical_selectors": _joined_values(
                    placement_events, "cuda_physical_selector"
                ),
                "worker_pids": _joined_values(placement_events, "worker_pid"),
                "event_count": len(request_events),
            }
        )
    return rows


def build_operator_metrics(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for event in events:
        if event.get("event") != "metric" or event.get("stage") != "compute.kernel_metrics":
            continue
        rows.append({field: event.get(field, "") for field in OPERATOR_METRIC_FIELDS})
    return rows


def build_graph_initialization_metrics(
    events: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    rows = []
    for event in events:
        if (
            event.get("event") != "metric"
            or event.get("stage") != "graph.initialize_service_metrics"
        ):
            continue
        rows.append(
            {field: event.get(field, "") for field in GRAPH_INITIALIZATION_METRIC_FIELDS}
        )
    return rows


def build_stage_aggregates(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate only completed stage durations; metric events are excluded."""
    grouped: MutableMapping[Tuple[str, str], List[Tuple[str, float]]] = defaultdict(list)
    for event in events:
        if event.get("event") != "end":
            continue
        duration = _as_float(event.get("wall_s"))
        if duration is None:
            continue
        key = (str(event.get("workload", "")), str(event.get("stage", "")))
        grouped[key].append((str(event.get("request_id", "")), duration))

    rows: List[Dict[str, Any]] = []
    for (workload, stage), samples in sorted(grouped.items()):
        durations = sorted(duration for _, duration in samples)
        rows.append(
            {
                "workload": workload,
                "stage": stage,
                "count": len(durations),
                "request_count": len({request_id for request_id, _ in samples if request_id}),
                "total_s": _rounded(sum(durations)),
                "mean_s": _rounded(sum(durations) / len(durations)),
                "min_s": _rounded(durations[0]),
                "p50_s": _rounded(_percentile(durations, 0.50)),
                "p95_s": _rounded(_percentile(durations, 0.95)),
                "max_s": _rounded(durations[-1]),
            }
        )
    return rows


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(execution_log: Path, output_dir: Path) -> Dict[str, int]:
    execution_log = Path(execution_log)
    output_dir = Path(output_dir)
    if not execution_log.is_file():
        raise FileNotFoundError(f"Execution log not found: {execution_log}")
    output_dir.mkdir(parents=True, exist_ok=True)

    events = read_stage_events(execution_log)
    request_rows = build_request_summaries(events)
    operator_rows = build_operator_metrics(events)
    graph_initialization_rows = build_graph_initialization_metrics(events)
    aggregate_rows = build_stage_aggregates(events)

    with (output_dir / "stage_events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True, default=str))
            handle.write("\n")
    _write_csv(
        output_dir / "request_stage_summary.csv",
        REQUEST_SUMMARY_FIELDS,
        request_rows,
    )
    _write_csv(
        output_dir / "operator_metrics.csv",
        OPERATOR_METRIC_FIELDS,
        operator_rows,
    )
    _write_csv(
        output_dir / "graph_initialization_metrics.csv",
        GRAPH_INITIALIZATION_METRIC_FIELDS,
        graph_initialization_rows,
    )
    _write_csv(
        output_dir / "stage_aggregate.csv",
        STAGE_AGGREGATE_FIELDS,
        aggregate_rows,
    )
    return {
        "events": len(events),
        "requests": len(request_rows),
        "operator_metrics": len(operator_rows),
        "graph_initialization_metrics": len(graph_initialization_rows),
        "stage_aggregates": len(aggregate_rows),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize YIGRAPH_STAGE records from an execution log."
    )
    parser.add_argument("--execution-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    counts = summarize(args.execution_log, args.output_dir)
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
