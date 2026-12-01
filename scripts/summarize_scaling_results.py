#!/usr/bin/env python3
"""Join benchmark-level scalability results with request-stage timings."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


USER_PATTERN = re.compile(r"-(\d+)u-")

SCALE_FIELDS = (
    "experiment",
    "users",
    "requests",
    "successful",
    "failed",
    "success_rate",
    "wall_s",
    "throughput_requests_per_s",
    "latency_mean_s",
    "latency_p95_s",
    "latency_max_s",
    "request_stage_mean_s",
    "llm_mean_s",
    "llm_p95_s",
    "llm_inference_mean_s",
    "llm_inference_p95_s",
    "llm_queue_mean_s",
    "llm_queue_p95_s",
    "graph_initialize_mean_s",
    "graph_initialize_rpc_mean_s",
    "graph_initialize_service_mean_s",
    "graph_initialize_nonservice_mean_s",
    "graph_decode_mean_s",
    "graph_build_mean_s",
    "graph_client_to_service_start_mean_s",
    "graph_service_to_client_resume_mean_s",
    "graph_initialize_calls_total",
    "mcp_wait_mean_s",
    "mcp_non_kernel_mean_s",
    "cpu_kernel_process_total_s",
    "cpu_kernel_process_mean_s",
    "native_kernel_mean_s",
    "native_admission_wait_mean_s",
    "gpu_requests",
    "gpu_kernel_total_ms",
    "gpu_kernel_mean_ms_per_gpu_request",
    "gpu_task_wall_mean_s_per_gpu_request",
    "devices",
    "cuda_physical_selectors",
    "worker_pids",
    "execution_backends",
    "native_thread_counts",
    "native_admission_limits",
    "native_admission_resources",
    "torch_intraop_thread_counts",
    "torch_interop_thread_counts",
)

WORKLOAD_FIELDS = (
    "users",
    "workload",
    "requests",
    "request_mean_s",
    "request_p95_s",
    "llm_mean_s",
    "llm_inference_mean_s",
    "llm_inference_p95_s",
    "llm_queue_mean_s",
    "llm_queue_p95_s",
    "graph_initialize_mean_s",
    "graph_initialize_rpc_mean_s",
    "graph_initialize_service_mean_s",
    "graph_initialize_nonservice_mean_s",
    "graph_decode_mean_s",
    "graph_build_mean_s",
    "graph_client_to_service_start_mean_s",
    "graph_service_to_client_resume_mean_s",
    "graph_initialize_calls_total",
    "mcp_wait_mean_s",
    "mcp_non_kernel_mean_s",
    "cpu_kernel_process_total_s",
    "cpu_kernel_process_mean_s",
    "native_kernel_mean_s",
    "native_admission_wait_mean_s",
    "gpu_requests",
    "gpu_kernel_total_ms",
    "gpu_kernel_mean_ms_per_gpu_request",
    "gpu_task_wall_mean_s_per_gpu_request",
    "devices",
    "cuda_physical_selectors",
    "execution_backends",
    "native_thread_counts",
    "native_admission_limits",
    "native_admission_resources",
    "torch_intraop_thread_counts",
    "torch_interop_thread_counts",
)


def _float(row: dict[str, str], key: str) -> float:
    try:
        value = float(row.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _joined(rows: list[dict[str, str]], field: str) -> str:
    values: set[str] = set()
    for row in rows:
        values.update(
            item.strip()
            for item in str(row.get(field, "")).split(";")
            if item.strip()
        )
    return ";".join(sorted(values))


def _summarize_requests(rows: list[dict[str, str]]) -> dict[str, object]:
    request_times = [_float(row, "request_total_s") for row in rows]
    llm_times = [_float(row, "llm_total_s") for row in rows]
    llm_inference = [_float(row, "llm_inference_s") for row in rows]
    llm_queue = [_float(row, "llm_queue_s") for row in rows]
    graph_init = [_float(row, "graph_initialize_s") for row in rows]
    graph_init_rpc = [_float(row, "graph_initialize_rpc_s") for row in rows]
    graph_init_service = [
        _float(row, "graph_initialize_service_s") for row in rows
    ]
    graph_init_nonservice = [
        _float(row, "graph_initialize_nonservice_s") for row in rows
    ]
    graph_decode = [_float(row, "graph_decode_s") for row in rows]
    graph_build = [_float(row, "graph_build_s") for row in rows]
    graph_client_to_service = [
        _float(row, "graph_client_to_service_start_s") for row in rows
    ]
    graph_service_to_client = [
        _float(row, "graph_service_to_client_resume_s") for row in rows
    ]
    mcp_wait = [_float(row, "mcp_wait_s") for row in rows]
    cpu_process = [_float(row, "cpu_kernel_process_s") for row in rows]
    native_kernel = [_float(row, "native_kernel_wall_s") for row in rows]
    native_admission = [_float(row, "native_admission_wait_s") for row in rows]
    gpu_rows = [row for row in rows if _float(row, "gpu_kernel_ms") > 0]
    gpu_kernel = [_float(row, "gpu_kernel_ms") for row in gpu_rows]
    gpu_task_wall = [_float(row, "gpu_task_wall_s") for row in gpu_rows]
    # Historical output calls this "non-kernel", but it is a residual rather
    # than pure MCP protocol overhead: it can include queueing behind another
    # request on the same worker. Prefer the explicitly named request field
    # when reading new summaries and retain the old output column for
    # compatibility with existing plotting scripts.
    mcp_non_kernel = []
    for row in rows:
        if "mcp_wait_residual_s" in row:
            residual = _float(row, "mcp_wait_residual_s")
        else:
            residual = max(
                0.0,
                _float(row, "mcp_wait_s")
                - _float(row, "cpu_kernel_wall_s")
                - _float(row, "gpu_task_wall_s"),
            )
        mcp_non_kernel.append(residual)
    return {
        "requests": len(rows),
        "request_mean_s": round(_mean(request_times), 6),
        "request_p95_s": round(_percentile(request_times, 0.95), 6),
        "llm_mean_s": round(_mean(llm_times), 6),
        "llm_p95_s": round(_percentile(llm_times, 0.95), 6),
        "llm_inference_mean_s": round(_mean(llm_inference), 6),
        "llm_inference_p95_s": round(_percentile(llm_inference, 0.95), 6),
        "llm_queue_mean_s": round(_mean(llm_queue), 6),
        "llm_queue_p95_s": round(_percentile(llm_queue, 0.95), 6),
        "graph_initialize_mean_s": round(_mean(graph_init), 6),
        "graph_initialize_rpc_mean_s": round(_mean(graph_init_rpc), 6),
        "graph_initialize_service_mean_s": round(_mean(graph_init_service), 6),
        "graph_initialize_nonservice_mean_s": round(
            _mean(graph_init_nonservice), 6
        ),
        "graph_decode_mean_s": round(_mean(graph_decode), 6),
        "graph_build_mean_s": round(_mean(graph_build), 6),
        "graph_client_to_service_start_mean_s": round(
            _mean(graph_client_to_service), 6
        ),
        "graph_service_to_client_resume_mean_s": round(
            _mean(graph_service_to_client), 6
        ),
        "graph_initialize_calls_total": int(
            sum(_float(row, "graph_initialize_calls") for row in rows)
        ),
        "mcp_wait_mean_s": round(_mean(mcp_wait), 6),
        "mcp_non_kernel_mean_s": round(_mean(mcp_non_kernel), 6),
        "cpu_kernel_process_total_s": round(sum(cpu_process), 6),
        "cpu_kernel_process_mean_s": round(_mean(cpu_process), 6),
        "native_kernel_mean_s": round(_mean(native_kernel), 6),
        "native_admission_wait_mean_s": round(_mean(native_admission), 6),
        "gpu_requests": len(gpu_rows),
        "gpu_kernel_total_ms": round(sum(gpu_kernel), 3),
        "gpu_kernel_mean_ms_per_gpu_request": round(_mean(gpu_kernel), 3),
        "gpu_task_wall_mean_s_per_gpu_request": round(_mean(gpu_task_wall), 6),
        "devices": _joined(rows, "devices"),
        "cuda_physical_selectors": _joined(rows, "cuda_physical_selectors"),
        "worker_pids": _joined(rows, "worker_pids"),
        "execution_backends": _joined(rows, "execution_backends"),
        "native_thread_counts": _joined(rows, "native_thread_counts"),
        "native_admission_limits": _joined(rows, "native_admission_limits"),
        "native_admission_resources": _joined(rows, "native_admission_resources"),
        "torch_intraop_thread_counts": _joined(rows, "torch_intraop_thread_counts"),
        "torch_interop_thread_counts": _joined(rows, "torch_interop_thread_counts"),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(benchmark_summary: Path, request_summary: Path, output_dir: Path) -> None:
    benchmark_rows = _read_csv(benchmark_summary)
    request_rows = _read_csv(request_summary)
    by_users: dict[int, list[dict[str, str]]] = defaultdict(list)
    by_users_workload: dict[tuple[int, str], list[dict[str, str]]] = defaultdict(list)
    for row in request_rows:
        match = USER_PATTERN.search(row.get("request_id", ""))
        if not match:
            continue
        users = int(match.group(1))
        by_users[users].append(row)
        by_users_workload[(users, row.get("workload", ""))].append(row)

    scale_rows: list[dict[str, object]] = []
    for benchmark in sorted(benchmark_rows, key=lambda row: int(row["users"])):
        users = int(benchmark["users"])
        stage = _summarize_requests(by_users.get(users, []))
        scale_rows.append(
            {
                "experiment": benchmark.get("experiment", ""),
                "users": users,
                "requests": benchmark.get("requests", ""),
                "successful": benchmark.get("successful", ""),
                "failed": benchmark.get("failed", ""),
                "success_rate": benchmark.get("success_rate", ""),
                "wall_s": benchmark.get("wall_s", ""),
                "throughput_requests_per_s": benchmark.get(
                    "throughput_requests_per_s", ""
                ),
                "latency_mean_s": benchmark.get("latency_mean_s", ""),
                "latency_p95_s": benchmark.get("latency_p95_s", ""),
                "latency_max_s": benchmark.get("latency_max_s", ""),
                "request_stage_mean_s": stage.pop("request_mean_s"),
                **stage,
            }
        )

    workload_rows: list[dict[str, object]] = []
    for (users, workload), rows in sorted(by_users_workload.items()):
        workload_rows.append(
            {
                "users": users,
                "workload": workload,
                **_summarize_requests(rows),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "scale_stage_summary.csv", SCALE_FIELDS, scale_rows)
    _write_csv(
        output_dir / "scale_workload_stage_summary.csv",
        WORKLOAD_FIELDS,
        workload_rows,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-summary", type=Path, required=True)
    parser.add_argument("--request-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summarize(args.benchmark_summary, args.request_summary, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
