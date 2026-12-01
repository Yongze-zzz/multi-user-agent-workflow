#!/usr/bin/env python3
"""Profile YiGraph scheduling resources by concurrency case and process role.

This sampler complements monitor_benchmark_resources.py.  It labels every
sample with the active benchmark user count, tracks the YiGraph/MCP and Ollama
process trees independently, and attributes NVIDIA SM utilization and VRAM to
YiGraph, Ollama, or unrelated external processes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import psutil
try:
    import pynvml as nvml
except ImportError:  # pragma: no cover - validated on the benchmark host
    nvml = None  # type: ignore[assignment]

try:
    from scripts.monitor_benchmark_resources import HostSampler, ProcessTreeSampler
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from monitor_benchmark_resources import HostSampler, ProcessTreeSampler


MIB = 1024 * 1024
GIB = 1024 * MIB
SUMMARY_FIELDS = [
    "phase",
    "users",
    "samples",
    "sampled_duration_s",
    "host_cpu_mean_percent",
    "host_cpu_max_percent",
    "yigraph_cpu_mean_cores",
    "yigraph_cpu_max_cores",
    "yigraph_cpu_mean_machine_percent",
    "yigraph_rss_mean_gib",
    "yigraph_rss_max_gib",
    "yigraph_process_count_max",
    "ollama_cpu_mean_cores",
    "ollama_cpu_max_cores",
    "ollama_cpu_mean_machine_percent",
    "ollama_rss_mean_gib",
    "ollama_rss_max_gib",
    "ollama_process_count_max",
    "gpu_device_util_mean_percent",
    "gpu_device_util_max_percent",
    "gpu_memory_mean_mib",
    "gpu_memory_max_mib",
    "yigraph_gpu_sm_mean_percent",
    "yigraph_gpu_sm_max_percent",
    "ollama_gpu_sm_mean_percent",
    "ollama_gpu_sm_max_percent",
    "external_gpu_sm_mean_percent",
    "external_gpu_sm_max_percent",
    "yigraph_gpu_memory_mean_mib",
    "yigraph_gpu_memory_max_mib",
    "ollama_gpu_memory_mean_mib",
    "ollama_gpu_memory_max_mib",
    "external_gpu_memory_mean_mib",
    "external_gpu_memory_max_mib",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def process_ids(group: dict[str, Any] | None) -> set[int]:
    if not group:
        return set()
    return {int(process["pid"]) for process in group.get("processes", [])}


def read_case(progress_path: Path) -> tuple[str, int]:
    try:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return "initialization", 0
    current = progress.get("current_case")
    if isinstance(current, dict) and current.get("users") is not None:
        return "case", int(current["users"])
    status = str(progress.get("status", "running"))
    if status == "running" and int(progress.get("completed_cases", 0)) == 0:
        return "initialization", 0
    return "transition", 0


def latest_process_utilization(
    handle: Any,
    since_timestamp_us: int,
) -> tuple[dict[int, dict[str, float]], int, str | None]:
    now_us = int(time.time() * 1_000_000)
    try:
        samples = nvml.nvmlDeviceGetProcessUtilization(handle, since_timestamp_us)
    except Exception as exc:
        return {}, now_us, str(exc)
    latest: dict[int, Any] = {}
    for sample in samples:
        pid = int(sample.pid)
        if pid not in latest or int(sample.timeStamp) > int(latest[pid].timeStamp):
            latest[pid] = sample
    values = {
        pid: {
            "sm_percent": float(sample.smUtil),
            "memory_percent": float(sample.memUtil),
            "timestamp_us": int(sample.timeStamp),
        }
        for pid, sample in latest.items()
    }
    return values, now_us, None


def compute_processes(handle: Any) -> list[dict[str, Any]]:
    getter = getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
    getter = getter or getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
    getter = getter or nvml.nvmlDeviceGetComputeRunningProcesses
    try:
        raw = getter(handle)
    except Exception:
        return []
    result = []
    for process in raw:
        used_bytes = getattr(process, "usedGpuMemory", None)
        used_mib = (
            float(used_bytes) / MIB
            if isinstance(used_bytes, int) and 0 <= used_bytes < 2**60
            else None
        )
        try:
            name = psutil.Process(int(process.pid)).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            name = None
        result.append(
            {"pid": int(process.pid), "name": name, "used_memory_mib": used_mib}
        )
    return result


def aggregate_gpu_role(
    pids: set[int],
    utilization: dict[int, dict[str, float]],
    processes: list[dict[str, Any]],
) -> dict[str, float]:
    return {
        "sm_percent": sum(
            utilization.get(pid, {}).get("sm_percent", 0.0) for pid in pids
        ),
        "memory_mib": sum(
            float(process.get("used_memory_mib") or 0.0)
            for process in processes
            if int(process["pid"]) in pids
        ),
    }


def sample_gpu(
    handle: Any,
    since_timestamp_us: int,
    yigraph_pids: set[int],
    ollama_pids: set[int],
) -> tuple[dict[str, Any], int]:
    utilization, next_timestamp_us, utilization_error = latest_process_utilization(
        handle, since_timestamp_us
    )
    processes = compute_processes(handle)
    all_process_pids = {int(process["pid"]) for process in processes}
    external_pids = all_process_pids - yigraph_pids - ollama_pids
    device_util = nvml.nvmlDeviceGetUtilizationRates(handle)
    memory = nvml.nvmlDeviceGetMemoryInfo(handle)
    return (
        {
            "device_util_percent": float(device_util.gpu),
            "device_memory_util_percent": float(device_util.memory),
            "device_memory_used_mib": float(memory.used) / MIB,
            "process_utilization": utilization,
            "process_utilization_error": utilization_error,
            "compute_processes": processes,
            "yigraph": aggregate_gpu_role(yigraph_pids, utilization, processes),
            "ollama": aggregate_gpu_role(ollama_pids, utilization, processes),
            "external": aggregate_gpu_role(external_pids, utilization, processes),
        },
        next_timestamp_us,
    )


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile per-case CPU, memory, and per-process GPU scheduling."
    )
    parser.add_argument("--root-pid", type=positive_int, required=True)
    parser.add_argument("--ollama-pid", type=positive_int, required=True)
    parser.add_argument("--progress-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--interval", type=positive_float, default=0.5)
    parser.add_argument("--gpu-index", type=int, default=0)
    return parser


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def maximum(values: list[float]) -> float:
    return max(values) if values else 0.0


def group_summary(
    phase: str,
    users: int,
    records: list[dict[str, Any]],
    interval: float,
) -> dict[str, Any]:
    def values(path: tuple[str, ...]) -> list[float]:
        result: list[float] = []
        for record in records:
            value: Any = record
            for part in path:
                value = value.get(part) if isinstance(value, dict) else None
            if value is not None:
                result.append(float(value))
        return result

    logical_cpus = psutil.cpu_count(logical=True) or 1
    y_cpu = values(("yigraph", "cpu_percent"))
    o_cpu = values(("ollama", "cpu_percent"))
    y_rss = values(("yigraph", "rss_bytes"))
    o_rss = values(("ollama", "rss_bytes"))
    return {
        "phase": phase,
        "users": users,
        "samples": len(records),
        "sampled_duration_s": len(records) * interval,
        "host_cpu_mean_percent": mean(values(("host", "cpu_percent"))),
        "host_cpu_max_percent": maximum(values(("host", "cpu_percent"))),
        "yigraph_cpu_mean_cores": mean(y_cpu) / 100.0,
        "yigraph_cpu_max_cores": maximum(y_cpu) / 100.0,
        "yigraph_cpu_mean_machine_percent": mean(y_cpu) / logical_cpus,
        "yigraph_rss_mean_gib": mean(y_rss) / GIB,
        "yigraph_rss_max_gib": maximum(y_rss) / GIB,
        "yigraph_process_count_max": int(
            maximum(values(("yigraph", "process_count")))
        ),
        "ollama_cpu_mean_cores": mean(o_cpu) / 100.0,
        "ollama_cpu_max_cores": maximum(o_cpu) / 100.0,
        "ollama_cpu_mean_machine_percent": mean(o_cpu) / logical_cpus,
        "ollama_rss_mean_gib": mean(o_rss) / GIB,
        "ollama_rss_max_gib": maximum(o_rss) / GIB,
        "ollama_process_count_max": int(
            maximum(values(("ollama", "process_count")))
        ),
        "gpu_device_util_mean_percent": mean(values(("gpu", "device_util_percent"))),
        "gpu_device_util_max_percent": maximum(values(("gpu", "device_util_percent"))),
        "gpu_memory_mean_mib": mean(values(("gpu", "device_memory_used_mib"))),
        "gpu_memory_max_mib": maximum(values(("gpu", "device_memory_used_mib"))),
        "yigraph_gpu_sm_mean_percent": mean(values(("gpu", "yigraph", "sm_percent"))),
        "yigraph_gpu_sm_max_percent": maximum(values(("gpu", "yigraph", "sm_percent"))),
        "ollama_gpu_sm_mean_percent": mean(values(("gpu", "ollama", "sm_percent"))),
        "ollama_gpu_sm_max_percent": maximum(values(("gpu", "ollama", "sm_percent"))),
        "external_gpu_sm_mean_percent": mean(values(("gpu", "external", "sm_percent"))),
        "external_gpu_sm_max_percent": maximum(values(("gpu", "external", "sm_percent"))),
        "yigraph_gpu_memory_mean_mib": mean(values(("gpu", "yigraph", "memory_mib"))),
        "yigraph_gpu_memory_max_mib": maximum(values(("gpu", "yigraph", "memory_mib"))),
        "ollama_gpu_memory_mean_mib": mean(values(("gpu", "ollama", "memory_mib"))),
        "ollama_gpu_memory_max_mib": maximum(values(("gpu", "ollama", "memory_mib"))),
        "external_gpu_memory_mean_mib": mean(values(("gpu", "external", "memory_mib"))),
        "external_gpu_memory_max_mib": maximum(values(("gpu", "external", "memory_mib"))),
    }


def run(args: argparse.Namespace) -> int:
    if nvml is None:
        print("ERROR: pynvml is required for per-process GPU profiling.", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=False)
    jsonl_path = args.output_dir / "scheduler-profile.jsonl"
    summary_path = args.output_dir / "scheduler-profile-summary.csv"
    metadata_path = args.output_dir / "scheduler-profile-metadata.json"

    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByIndex(args.gpu_index)
    gpu_uuid = nvml.nvmlDeviceGetUUID(handle)
    if isinstance(gpu_uuid, bytes):
        gpu_uuid = gpu_uuid.decode("utf-8", errors="replace")
    metadata = {
        "schema_version": 1,
        "started_at_utc": utc_now(),
        "root_pid": args.root_pid,
        "ollama_pid": args.ollama_pid,
        "progress_file": str(args.progress_file),
        "interval_s": args.interval,
        "gpu_index": args.gpu_index,
        "gpu_uuid": str(gpu_uuid),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "cpu_units": "100 percent equals one logical CPU core",
        "gpu_process_units": "per-process NVML SM utilization percent",
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    stop = False

    def handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    previous_sigint = signal.signal(signal.SIGINT, handle_signal)
    previous_sigterm = signal.signal(signal.SIGTERM, handle_signal)
    host_sampler = HostSampler()
    yigraph_sampler = ProcessTreeSampler(args.root_pid)
    ollama_sampler = ProcessTreeSampler(args.ollama_pid)
    started = time.monotonic()
    next_sample = started
    gpu_since_us = int(time.time() * 1_000_000)
    records: list[dict[str, Any]] = []
    sequence = 0

    try:
        with jsonl_path.open("x", encoding="utf-8", buffering=1) as output:
            while not stop:
                delay = max(0.0, next_sample - time.monotonic())
                if delay:
                    time.sleep(delay)
                now_monotonic = time.monotonic()
                now_wall = time.time()
                yigraph = yigraph_sampler.sample(now_monotonic, now_wall)
                ollama = ollama_sampler.sample(now_monotonic, now_wall)
                if yigraph is None or not yigraph.get("exists"):
                    break
                phase, users = read_case(args.progress_file)
                gpu, gpu_since_us = sample_gpu(
                    handle,
                    gpu_since_us,
                    process_ids(yigraph),
                    process_ids(ollama),
                )
                record = {
                    "record_type": "sample",
                    "sequence": sequence,
                    "timestamp_utc": utc_now(),
                    "elapsed_s": now_monotonic - started,
                    "phase": phase,
                    "users": users,
                    "host": host_sampler.sample(),
                    "yigraph": yigraph,
                    "ollama": ollama,
                    "gpu": gpu,
                }
                records.append(record)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                sequence += 1
                next_sample += args.interval
                if next_sample <= now_monotonic:
                    missed = int((now_monotonic - next_sample) // args.interval) + 1
                    next_sample += missed * args.interval
    finally:
        nvml.nvmlShutdown()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(record["phase"], int(record["users"]))].append(record)
    summaries = [
        group_summary(phase, users, group_records, args.interval)
        for (phase, users), group_records in sorted(
            grouped.items(), key=lambda item: (item[0][1], item[0][0])
        )
    ]
    with summary_path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"SCHEDULER_PROFILE_JSONL={jsonl_path}")
    print(f"SCHEDULER_PROFILE_SUMMARY={summary_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
