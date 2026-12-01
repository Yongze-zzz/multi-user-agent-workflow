#!/usr/bin/env python3
"""Aggregate latency, stage, kernel, and resource metrics for the NL stress run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import (
    build_operator_metrics,
    build_request_summaries,
    read_stage_events,
)


CASE_RE = re.compile(r"native-nl-(\d+)u(?:-rep(\d+))?-")
RESOURCE_METRICS = (
    "host_cpu_percent",
    "yigraph_cpu_cores",
    "ollama_cpu_cores",
    "gpu_device_util_percent",
    "yigraph_gpu_sm_percent",
    "ollama_gpu_sm_percent",
    "yigraph_rss_mib",
    "ollama_rss_mib",
    "yigraph_gpu_memory_mib",
    "ollama_gpu_memory_mib",
)
EXTERNAL_RESOURCE_METRICS = (
    "host_cpu_percent",
    "yigraph_cpu_cores",
    "yigraph_cpu_percent_of_machine",
    "yigraph_rss_mib",
    "yigraph_thread_count",
    "gpu_device_util_percent",
    "gpu_memory_used_mib",
    "gpu_power_w",
    "gpu_temperature_c",
    "gpu_compute_process_count",
    "yigraph_gpu_memory_mib",
    "ollama_gpu_device_util_percent",
    "ollama_gpu_memory_mib",
    "ollama_gpu_power_w",
    "ollama_gpu_temperature_c",
)


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _case_users(request_id: str) -> int | None:
    matched = CASE_RE.search(request_id)
    return int(matched.group(1)) if matched else None


def _case_repetition(request_id: str) -> int:
    matched = CASE_RE.search(request_id)
    return int(matched.group(2) or 1) if matched else 1


def summarize_resources(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cpu_capacity = os.cpu_count() or 1
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("phase", "unknown"))].append(row)
    summaries: list[dict[str, Any]] = []
    for phase, samples in grouped.items():
        elapsed = [value for row in samples if (value := _number(row.get("elapsed_s"))) is not None]
        summary: dict[str, Any] = {
            "phase": phase,
            "samples": len(samples),
            "sampled_duration_s": _rounded(max(elapsed) - min(elapsed)) if elapsed else None,
            "cpu_capacity_cores": cpu_capacity,
        }
        for metric in RESOURCE_METRICS:
            values = [value for row in samples if (value := _number(row.get(metric))) is not None]
            summary[f"{metric}_mean"] = _rounded(mean(values)) if values else None
            summary[f"{metric}_p95"] = _rounded(_percentile(values, 0.95))
            summary[f"{metric}_max"] = _rounded(max(values)) if values else None
            if metric in {"yigraph_cpu_cores", "ollama_cpu_cores"}:
                summary[f"{metric}_capacity_clamped_mean"] = (
                    _rounded(mean(min(value, cpu_capacity) for value in values))
                    if values
                    else None
                )
            if metric in {
                "yigraph_cpu_cores",
                "ollama_cpu_cores",
                "yigraph_gpu_sm_percent",
                "ollama_gpu_sm_percent",
            }:
                summary[f"{metric}_active_fraction"] = (
                    _rounded(sum(value > 1.0 for value in values) / len(values))
                    if values
                    else None
                )
        summaries.append(summary)
    return sorted(summaries, key=lambda row: str(row["phase"]))


def _json_list(value: Any) -> list[Mapping[str, Any]]:
    if not value:
        return []
    if isinstance(value, list):
        decoded = value
    else:
        try:
            decoded = json.loads(str(value))
        except (TypeError, ValueError, json.JSONDecodeError):
            return []
    if not isinstance(decoded, list):
        return []
    return [item for item in decoded if isinstance(item, Mapping)]


def _case_intervals(
    events: Iterable[Mapping[str, Any]],
) -> dict[tuple[int, int], tuple[float, float]]:
    boundaries: dict[tuple[int, int], list[float]] = defaultdict(list)
    for event in events:
        if event.get("stage") != "request.total":
            continue
        case = _case_users(str(event.get("request_id", "")))
        timestamp_ns = _number(event.get("timestamp_ns"))
        if case is not None and timestamp_ns is not None:
            repetition = _case_repetition(str(event.get("request_id", "")))
            boundaries[(case, repetition)].append(
                timestamp_ns / 1_000_000_000.0
            )
    return {
        case_repetition: (min(timestamps), max(timestamps))
        for case_repetition, timestamps in boundaries.items()
        if len(timestamps) >= 2
    }


def _external_sample(row: Mapping[str, Any]) -> dict[str, Any] | None:
    try:
        timestamp_s = datetime.fromisoformat(str(row["timestamp_utc"])).timestamp()
    except (KeyError, TypeError, ValueError):
        return None

    processes = _json_list(row.get("processes_json"))
    yigraph_pids = {
        int(pid)
        for process in processes
        if (pid := _number(process.get("pid"))) is not None
    }
    logical_map = _json_list(row.get("logical_gpu_map_json"))
    physical_index = None
    if logical_map:
        physical_index = _number(logical_map[0].get("physical_index"))
    gpus = _json_list(row.get("gpus_json"))
    target_gpu = next(
        (
            gpu
            for gpu in gpus
            if physical_index is not None
            and _number(gpu.get("physical_index")) == physical_index
        ),
        gpus[0] if len(gpus) == 1 else None,
    )
    compute_processes = _json_list(
        target_gpu.get("compute_processes") if target_gpu else None
    )
    yigraph_gpu_memory = 0.0
    ollama_gpu_memory = 0.0
    for process in compute_processes:
        memory = _number(process.get("used_memory_mib")) or 0.0
        pid = _number(process.get("pid"))
        name = str(process.get("process_name", "")).lower()
        if pid is not None and int(pid) in yigraph_pids:
            yigraph_gpu_memory += memory

    ollama_gpu = None
    for gpu in gpus:
        gpu_processes = _json_list(gpu.get("compute_processes"))
        gpu_ollama_memory = sum(
            _number(process.get("used_memory_mib")) or 0.0
            for process in gpu_processes
            if "ollama" in str(process.get("process_name", "")).lower()
            or "llama" in str(process.get("process_name", "")).lower()
        )
        if gpu_ollama_memory > 0.0:
            ollama_gpu_memory += gpu_ollama_memory
            if ollama_gpu is None:
                ollama_gpu = gpu

    process_cpu_percent = _number(row.get("process_tree_cpu_percent"))
    sample: dict[str, Any] = {
        "timestamp_s": timestamp_s,
        "host_cpu_percent": _number(row.get("host_cpu_percent")),
        "yigraph_cpu_cores": (
            process_cpu_percent / 100.0 if process_cpu_percent is not None else None
        ),
        "yigraph_cpu_percent_of_machine": _number(
            row.get("process_tree_cpu_percent_of_machine")
        ),
        "yigraph_rss_mib": (
            (_number(row.get("process_tree_rss_bytes")) or 0.0) / (1024.0 * 1024.0)
        ),
        "yigraph_thread_count": _number(row.get("process_tree_thread_count")),
        "gpu_device_util_percent": (
            _number(target_gpu.get("utilization_gpu_percent")) if target_gpu else None
        ),
        "gpu_memory_used_mib": (
            _number(target_gpu.get("memory_used_mib")) if target_gpu else None
        ),
        "gpu_power_w": _number(target_gpu.get("power_w")) if target_gpu else None,
        "gpu_temperature_c": (
            _number(target_gpu.get("temperature_c")) if target_gpu else None
        ),
        "gpu_compute_process_count": len(compute_processes),
        "yigraph_gpu_memory_mib": yigraph_gpu_memory,
        "ollama_gpu_device_util_percent": (
            _number(ollama_gpu.get("utilization_gpu_percent"))
            if ollama_gpu
            else None
        ),
        "ollama_gpu_memory_mib": ollama_gpu_memory,
        "ollama_gpu_power_w": (
            _number(ollama_gpu.get("power_w")) if ollama_gpu else None
        ),
        "ollama_gpu_temperature_c": (
            _number(ollama_gpu.get("temperature_c")) if ollama_gpu else None
        ),
    }
    return sample


def summarize_external_resources(
    rows: Iterable[Mapping[str, Any]],
    events: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize out-of-process samples over each formal concurrency case.

    The external monitor is not delayed by the benchmark's Python GIL, so its
    process CPU deltas are the authoritative CPU-utilization measurement.
    """
    intervals = _case_intervals(events)
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        sample = _external_sample(row)
        if sample is None:
            continue
        timestamp_s = float(sample["timestamp_s"])
        for case_repetition, (started_s, ended_s) in intervals.items():
            if started_s <= timestamp_s <= ended_s:
                grouped[case_repetition].append(sample)
                break

    summaries: list[dict[str, Any]] = []
    for case, repetition in sorted(grouped):
        samples = grouped[(case, repetition)]
        timestamps = [float(sample["timestamp_s"]) for sample in samples]
        summary: dict[str, Any] = {
            "phase": f"case.{case}u.rep{repetition}",
            "case_users": case,
            "repetition": repetition,
            "samples": len(samples),
            "sampled_duration_s": _rounded(max(timestamps) - min(timestamps)),
        }
        for metric in EXTERNAL_RESOURCE_METRICS:
            values = [
                value
                for sample in samples
                if (value := _number(sample.get(metric))) is not None
            ]
            summary[f"{metric}_mean"] = _rounded(mean(values)) if values else None
            summary[f"{metric}_p95"] = _rounded(_percentile(values, 0.95))
            summary[f"{metric}_max"] = _rounded(max(values)) if values else None
            if metric in {"yigraph_cpu_cores", "gpu_device_util_percent"}:
                summary[f"{metric}_active_fraction"] = (
                    _rounded(sum(value > 1.0 for value in values) / len(values))
                    if values
                    else None
                )
        summaries.append(summary)
    return summaries


def summarize_cases(
    request_rows: Iterable[Mapping[str, Any]],
    trace_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    requests: dict[tuple[str, int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in request_rows:
        case = int(row["case_users"])
        repetition = int(row.get("repetition") or 1)
        label = str(row.get("case_label") or "unlabeled")
        requests[(label, case, repetition)].append(row)
    traces: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in trace_rows:
        request_id = str(row.get("request_id", ""))
        case = _case_users(request_id)
        if case is not None:
            traces[(case, _case_repetition(request_id))].append(row)

    summaries: list[dict[str, Any]] = []
    for label, case, repetition in sorted(requests):
        rows = requests[(label, case, repetition)]
        trace = traces.get((case, repetition), [])
        latencies = [float(row["latency_s"]) for row in rows]
        starts = [float(row["started_s"]) for row in rows]
        ends = [float(row["ended_s"]) for row in rows]
        makespan = max(ends) - min(starts)

        def trace_sum(field: str) -> float:
            return sum(_number(row.get(field)) or 0.0 for row in trace)

        cpu_wall = trace_sum("cpu_kernel_wall_s")
        cpu_process = trace_sum("cpu_kernel_process_s")
        summaries.append(
            {
                "case_label": label,
                "result_mode": str(rows[0].get("result_mode") or "unknown"),
                "case_users": case,
                "repetition": repetition,
                "requests": len(rows),
                "successful": sum(row.get("status") == "success" for row in rows),
                "makespan_s": _rounded(makespan),
                "throughput_requests_per_s": _rounded(len(rows) / makespan),
                "latency_mean_s": _rounded(mean(latencies)),
                "latency_p50_s": _rounded(_percentile(latencies, 0.50)),
                "latency_p95_s": _rounded(_percentile(latencies, 0.95)),
                "latency_max_s": _rounded(max(latencies)),
                "llm_total_s_sum": _rounded(trace_sum("llm_total_s")),
                "llm_inference_s_sum": _rounded(trace_sum("llm_inference_s")),
                "llm_queue_s_sum": _rounded(trace_sum("llm_queue_s")),
                "workflow_plan_dag_s_sum": _rounded(trace_sum("workflow_plan_dag_s")),
                "workflow_execute_dag_s_sum": _rounded(trace_sum("workflow_execute_dag_s")),
                "mcp_wait_s_sum": _rounded(trace_sum("mcp_wait_s")),
                "cpu_kernel_wall_s_sum": _rounded(cpu_wall),
                "cpu_kernel_process_s_sum": _rounded(cpu_process),
                "cpu_kernel_equivalent_cores": _rounded(cpu_process / cpu_wall) if cpu_wall else None,
                "native_kernel_wall_s_sum": _rounded(trace_sum("native_kernel_wall_s")),
                "native_service_wall_s_sum": _rounded(
                    trace_sum("native_service_wall_s")
                ),
                "native_admission_wait_s_sum": _rounded(trace_sum("native_admission_wait_s")),
                "mcp_executor_queue_wait_s_sum": _rounded(
                    trace_sum("mcp_executor_queue_wait_s")
                ),
                "gpu_kernel_ms_sum": _rounded(trace_sum("gpu_kernel_ms")),
                "gpu_result_d2h_ms_sum": _rounded(
                    trace_sum("gpu_result_d2h_ms")
                ),
                "gpu_result_d2h_bytes_sum": int(
                    trace_sum("gpu_result_d2h_bytes")
                ),
                "gpu_task_wall_s_sum": _rounded(trace_sum("gpu_task_wall_s")),
                "topk_selection_s_sum": _rounded(
                    trace_sum("native_topk_selection_wall_s")
                ),
                "cpp_to_python_s_sum": _rounded(
                    trace_sum("native_result_conversion_wall_s")
                ),
                "python_serialize_s_sum": _rounded(
                    trace_sum("result_python_serialize_wall_s")
                ),
                "json_encode_s_sum": _rounded(trace_sum("json_encode_wall_s")),
                "json_response_bytes_sum": int(trace_sum("json_response_bytes")),
                "client_parse_s_sum": _rounded(
                    trace_sum("client_json_parse_wall_s")
                ),
                "mcp_response_bytes_sum": int(trace_sum("mcp_response_bytes")),
                "mcp_round_trip_s_sum": _rounded(trace_sum("mcp_round_trip_s")),
                "rpc_outbound_residual_s_sum": _rounded(
                    trace_sum("rpc_outbound_dispatch_residual_s")
                ),
                "rpc_inbound_residual_s_sum": _rounded(
                    trace_sum("rpc_inbound_protocol_residual_s")
                ),
                "python_postprocess_s_sum": _rounded(
                    trace_sum("python_postprocess_wall_s")
                ),
            }
        )
    return summaries


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_result_path_breakdown(
    events: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    events = list(events)
    postprocess_by_request: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for event in events:
        if (
            event.get("event") == "metric"
            and event.get("stage") == "compute.result_postprocess_metrics"
        ):
            postprocess_by_request[str(event.get("request_id", ""))].append(event)
    rows: list[dict[str, Any]] = []
    for event in events:
        if (
            event.get("event") != "metric"
            or event.get("stage") != "compute.kernel_metrics"
        ):
            continue
        request_id = str(event.get("request_id", ""))
        postprocess = next(
            (
                item
                for item in postprocess_by_request.get(request_id, [])
                if str(item.get("algorithm", "")) == str(event.get("algorithm", ""))
            ),
            None,
        )
        rows.append(
            {
                "request_id": request_id,
                "case_users": _case_users(request_id),
                "repetition": _case_repetition(request_id),
                "step_id": event.get("step_id"),
                "algorithm": event.get("algorithm"),
                "execution_backend": event.get("execution_backend"),
                "result_mode_requested": event.get("native_result_mode_requested"),
                "result_mode_effective": event.get("native_result_mode_effective"),
                "full_result_items": event.get("native_full_result_items"),
                "returned_items": event.get("native_returned_items"),
                "topk_k": event.get("native_topk_k"),
                "topk_location": event.get("native_topk_location"),
                "topk_selection_s": event.get("native_topk_selection_wall_s"),
                "gpu_result_d2h_ms": event.get("gpu_result_d2h_ms"),
                "gpu_result_d2h_bytes": event.get("gpu_result_d2h_bytes"),
                "gpu_result_d2h_reduced": event.get("gpu_result_d2h_reduced"),
                "cpp_to_python_s": event.get("native_result_conversion_wall_s"),
                "python_serialization_s": event.get(
                    "result_python_serialize_wall_s"
                ),
                "json_encode_s": event.get("json_encode_wall_s"),
                "json_response_bytes": event.get("json_response_bytes"),
                "mcp_response_bytes": event.get("mcp_response_bytes"),
                "client_parse_s": event.get("client_json_parse_wall_s"),
                "mcp_round_trip_s": event.get("mcp_round_trip_s"),
                "mcp_executor_queue_s": event.get("mcp_executor_queue_wait_s"),
                "native_admission_queue_s": event.get("native_admission_wait_s"),
                "native_algorithm_s": event.get("native_kernel_wall_s"),
                "native_service_s": event.get("native_service_wall_s"),
                "python_postprocess_s": (
                    postprocess.get("python_postprocess_wall_s") if postprocess else None
                ),
                "python_postprocess_input_items": (
                    postprocess.get("python_postprocess_input_items")
                    if postprocess
                    else None
                ),
                "graph_algorithm_call_count": event.get(
                    "native_graph_algorithm_call_count"
                ),
                "topk_operation_count": event.get("native_topk_operation_count"),
            }
        )
    return rows


def summarize_cpu_overlap(
    operator_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for row in operator_rows:
        if "betweenness" not in str(row.get("algorithm", "")):
            continue
        request_id = str(row.get("request_id", ""))
        case = _case_users(request_id)
        started = _number(row.get("native_execution_started_ns"))
        ended = _number(row.get("native_execution_ended_ns"))
        if case is None or started is None or ended is None or ended <= started:
            continue
        grouped[(case, _case_repetition(request_id))].append(
            (int(started), int(ended))
        )
    summaries = []
    for (case, repetition), intervals in sorted(grouped.items()):
        boundaries = []
        for started, ended in intervals:
            boundaries.extend(((started, 1), (ended, -1)))
        active = 0
        maximum = 0
        for _timestamp, delta in sorted(boundaries, key=lambda item: (item[0], item[1])):
            active += delta
            maximum = max(maximum, active)
        pair_overlap_ns = 0
        for index, (left_start, left_end) in enumerate(intervals):
            for right_start, right_end in intervals[index + 1 :]:
                pair_overlap_ns += max(
                    0, min(left_end, right_end) - max(left_start, right_start)
                )
        summaries.append(
            {
                "case_users": case,
                "repetition": repetition,
                "bc_calls": len(intervals),
                "max_concurrent_bc": maximum,
                "pairwise_overlap_s": round(pair_overlap_ns / 1e9, 6),
            }
        )
    return summaries


def analyze(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    request_rows = _read_csv(run_dir / "requests.csv")
    resource_rows = _read_csv(run_dir / "resource_samples.csv")
    events = read_stage_events(run_dir / "execution.log")
    trace_rows = build_request_summaries(events)
    operator_rows = build_operator_metrics(events)
    result_path_rows = build_result_path_breakdown(events)
    case_rows = summarize_cases(request_rows, trace_rows)
    resource_summary = summarize_resources(resource_rows)
    external_summary: list[dict[str, Any]] = []
    external_paths = sorted((run_dir / "external-resources").glob("*.csv"))
    if external_paths:
        external_rows: list[dict[str, str]] = []
        for path in external_paths:
            external_rows.extend(_read_csv(path))
        external_summary = summarize_external_resources(external_rows, events)
    external_by_case = {
        (int(row["case_users"]), int(row["repetition"])): row
        for row in external_summary
    }
    for case_row in case_rows:
        resource_row = external_by_case.get(
            (int(case_row["case_users"]), int(case_row["repetition"]))
        )
        if resource_row is None:
            continue
        for key, value in resource_row.items():
            if key not in {"phase", "case_users", "repetition"}:
                case_row[f"external_{key}"] = value
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "case_performance.csv", case_rows)
    _write_csv(output_dir / "operator_metrics.csv", operator_rows)
    _write_csv(output_dir / "result_path_breakdown.csv", result_path_rows)
    _write_csv(output_dir / "phase_resources.csv", resource_summary)
    _write_csv(output_dir / "external_phase_resources.csv", external_summary)
    result = {
        "cases": case_rows,
        "phases": resource_summary,
        "external_phases": external_summary,
        "cpu_overlap": summarize_cpu_overlap(operator_rows),
        "aggregation_semantics": {
            "suffix_sum": (
                "sum over calls/requests in one gated repetition; concurrent sums "
                "are work totals and are not additive with makespan"
            ),
            "makespan": "max request end minus min request start within one repetition",
            "latency_percentiles": "request distribution within one repetition",
        },
    }
    (output_dir / "performance_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.run_dir / "analysis"
    result = analyze(args.run_dir, output_dir)
    print(
        json.dumps(
            {
                "cases": len(result["cases"]),
                "phases": len(result["phases"]),
                "external_phases": len(result["external_phases"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
