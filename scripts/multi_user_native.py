#!/usr/bin/env python3
"""Drive concurrent users through YiGraph's native shared AAGEngine.

This intentionally mirrors the web service architecture: all users share one
AAGEngine/Scheduler instance.  It is a baseline harness, not a replacement
scheduler.  Use ``--execution serialized`` for a simple FCFS control run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from aag.config.engine_config import load_config_from_yaml
from aag.engine.aag_engine import AAGEngine
from aag.utils.path_utils import DEFAULT_CONFIG_PATH


DEFAULT_QUERIES = (
    "Run PageRank on the current transaction graph and return the top 10 accounts.",
    "Compute degree centrality on the current transaction graph and return the top 10 accounts.",
    "How many weakly connected components are in the current directed transaction graph?",
    "Check whether the current transaction graph is a directed acyclic graph.",
)


@dataclass
class RequestRecord:
    user_id: int
    request_id: int
    query: str
    arrival_s: float
    service_start_s: float
    end_s: float
    queue_s: float
    latency_s: float
    status: str
    error: str | None
    result_preview: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Concurrent-user baseline for YiGraph's native scheduler"
    )
    parser.add_argument("--users", type=int, default=2)
    parser.add_argument("--requests-per-user", type=int, default=1)
    parser.add_argument(
        "--execution",
        choices=("shared", "serialized"),
        default="shared",
        help="shared: native concurrent singleton; serialized: FCFS lock control",
    )
    parser.add_argument("--dataset", default="AMLSim1K")
    parser.add_argument("--dataset-type", default="graph")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.users < 1 or args.requests_per_user < 1:
        parser.error("--users and --requests-per-user must be positive")
    return args


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction)))
    return ordered[index]


def default_output_path(execution: str, users: int) -> Path:
    runtime_root = Path(os.environ.get("YIGRAPH_HOME", Path.cwd()))
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return runtime_root / "results" / f"native-{execution}-{users}u-{timestamp}.json"


async def main() -> int:
    args = parse_args()
    output_path = args.output or default_output_path(args.execution, args.users)
    init_started = time.perf_counter()
    engine = AAGEngine(load_config_from_yaml(str(DEFAULT_CONFIG_PATH)))
    selected = engine.specific_dataset(args.dataset, args.dataset_type)
    if selected is None:
        raise RuntimeError(f"Dataset not found or not selected: {args.dataset}")

    # Match the web runtime: establish native MCP computing engines before
    # accepting user traffic, while keeping this startup out of request latency.
    if not engine.scheduler.computing_engine._initialized:
        await engine.scheduler.computing_engine.initialize()
    initialization_s = time.perf_counter() - init_started

    start_gate = asyncio.Event()
    fcfs_lock = asyncio.Lock() if args.execution == "serialized" else None
    records: list[RequestRecord] = []
    active = 0
    max_active = 0
    active_lock = asyncio.Lock()
    benchmark_started = time.perf_counter()

    async def execute_request(user_id: int, request_id: int) -> None:
        nonlocal active, max_active
        query_index = ((user_id - 1) * args.requests_per_user + request_id - 1) % len(DEFAULT_QUERIES)
        query = DEFAULT_QUERIES[query_index]
        await start_gate.wait()
        arrival = time.perf_counter()
        service_start = arrival
        status = "ok"
        error: str | None = None
        result: Any = None

        try:
            if fcfs_lock is not None:
                async with fcfs_lock:
                    service_start = time.perf_counter()
                    async with active_lock:
                        active += 1
                        max_active = max(max_active, active)
                    try:
                        result = await asyncio.wait_for(
                            engine.run(query, mode="normal"), timeout=args.timeout
                        )
                    finally:
                        async with active_lock:
                            active -= 1
            else:
                async with active_lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    result = await asyncio.wait_for(
                        engine.run(query, mode="normal"), timeout=args.timeout
                    )
                finally:
                    async with active_lock:
                        active -= 1
        except asyncio.TimeoutError:
            status = "timeout"
            error = f"request exceeded {args.timeout:.1f}s"
        except BaseException as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"

        ended = time.perf_counter()
        records.append(
            RequestRecord(
                user_id=user_id,
                request_id=request_id,
                query=query,
                arrival_s=arrival - benchmark_started,
                service_start_s=service_start - benchmark_started,
                end_s=ended - benchmark_started,
                queue_s=service_start - arrival,
                latency_s=ended - arrival,
                status=status,
                error=error,
                result_preview=str(result or "").replace("\n", " ")[:500],
            )
        )

    async def user_session(user_id: int) -> None:
        for request_id in range(1, args.requests_per_user + 1):
            await execute_request(user_id, request_id)

    tasks = [asyncio.create_task(user_session(user_id)) for user_id in range(1, args.users + 1)]
    start_gate.set()
    await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - benchmark_started

    try:
        await engine.shutdown()
    except BaseException as exc:
        shutdown_error = f"{type(exc).__name__}: {exc}"
    else:
        shutdown_error = None

    records.sort(key=lambda row: (row.user_id, row.request_id))
    latencies = [row.latency_s for row in records]
    successful = [row for row in records if row.status == "ok"]
    summary = {
        "requests": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "success_rate": len(successful) / len(records) if records else 0.0,
        "wall_s": wall_s,
        "throughput_requests_per_s": len(records) / wall_s if wall_s else 0.0,
        "latency_mean_s": statistics.fmean(latencies) if latencies else None,
        "latency_p50_s": percentile(latencies, 0.50),
        "latency_p95_s": percentile(latencies, 0.95),
        "latency_max_s": max(latencies) if latencies else None,
        "max_active_requests": max_active,
    }
    report = {
        "benchmark": "yigraph-native-multi-user",
        "architecture": "one shared AAGEngine/Scheduler, matching EngineService singleton",
        "execution": args.execution,
        "users": args.users,
        "requests_per_user": args.requests_per_user,
        "dataset": args.dataset,
        "dataset_type": args.dataset_type,
        "initialization_s": initialization_s,
        "shutdown_error": shutdown_error,
        "summary": summary,
        "records": [asdict(row) for row in records],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BENCHMARK_RESULT=" + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"BENCHMARK_OUTPUT={output_path}", flush=True)
    return 0 if summary["failed"] == 0 and shutdown_error is None else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
