#!/usr/bin/env python3
"""Stress concurrent native graph operators under a fixed CPU-thread budget."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aag.computing_engine.native.backend import NativeGraphExecutor
from scripts.stress_native_graph_scaling import _PeakRss


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _configurations(value: str) -> list[tuple[int, int]]:
    result = []
    for item in value.split(","):
        users, threads = item.strip().split(":", 1)
        result.append((_positive_int(users), _positive_int(threads)))
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=_positive_int, default=256_000)
    parser.add_argument("--edges", type=_positive_int, default=2_048_000)
    parser.add_argument("--k", type=_positive_int, default=512)
    parser.add_argument(
        "--configurations",
        type=_configurations,
        default=[(1, 32), (2, 16), (4, 8), (8, 4)],
        help="comma-separated users:threads_per_operator pairs",
    )
    parser.add_argument("--repeats", type=_positive_int, default=2)
    parser.add_argument(
        "--max-concurrent-ops",
        type=_positive_int,
        help="native admission limit; defaults to the largest user count",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/native_graph_concurrency.csv"))
    return parser


def _one_batch(
    executor: NativeGraphExecutor,
    graph: nx.Graph,
    *,
    users: int,
    k: int,
    seed: int,
) -> dict[str, float]:
    barrier = threading.Barrier(users)

    def invoke(user: int) -> dict[str, float]:
        barrier.wait()
        started = time.perf_counter()
        result = executor.betweenness_centrality(
            graph,
            k=k,
            seed=seed + user,
            weight=None,
        )
        return {
            "latency_s": time.perf_counter() - started,
            "native_kernel_s": float(result.metrics["native_kernel_wall_s"]),
            "native_admission_wait_s": float(
                result.metrics["native_admission_wait_s"]
            ),
            "native_execution_started_ns": float(
                result.metrics["native_execution_started_ns"]
            ),
            "native_execution_ended_ns": float(
                result.metrics["native_execution_ended_ns"]
            ),
        }

    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    with _PeakRss() as memory, ThreadPoolExecutor(max_workers=users) as pool:
        samples = list(pool.map(invoke, range(users)))
    batch_wall_s = time.perf_counter() - wall_started
    process_cpu_s = time.process_time() - cpu_started
    latencies = [sample["latency_s"] for sample in samples]
    events: list[tuple[float, int]] = []
    for sample in samples:
        # Sort end events before start events at an identical timestamp so
        # adjacent (non-overlapping) calls are never counted as concurrent.
        events.append((sample["native_execution_started_ns"], 1))
        events.append((sample["native_execution_ended_ns"], -1))
    active = 0
    max_concurrent = 0
    for _timestamp, delta in sorted(events, key=lambda event: (event[0], event[1])):
        active += delta
        max_concurrent = max(max_concurrent, active)

    overlap_ns = 0.0
    if len(samples) == 2:
        overlap_ns = max(
            0.0,
            min(sample["native_execution_ended_ns"] for sample in samples)
            - max(sample["native_execution_started_ns"] for sample in samples),
        )
    return {
        "batch_wall_s": batch_wall_s,
        "process_cpu_s": process_cpu_s,
        "effective_cpu_cores": process_cpu_s / batch_wall_s,
        "throughput_ops_s": users / batch_wall_s,
        "mean_latency_s": statistics.mean(latencies),
        "max_latency_s": max(latencies),
        "mean_native_kernel_s": statistics.mean(
            sample["native_kernel_s"] for sample in samples
        ),
        "mean_admission_wait_s": statistics.mean(
            sample["native_admission_wait_s"] for sample in samples
        ),
        "max_concurrent_native_execution": float(max_concurrent),
        "two_call_native_overlap_s": overlap_ns / 1e9,
        "peak_rss_mb": memory.peak / (1024 * 1024),
    }


def main() -> int:
    args = _parser().parse_args()
    if args.k > args.nodes:
        raise SystemExit("--k cannot exceed --nodes")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    # Independent OpenMP teams otherwise bind to the same set of places. Let
    # the OS distribute admitted teams; total threads remain explicitly bounded.
    os.environ.setdefault("OMP_PROC_BIND", "false")
    admission_limit = args.max_concurrent_ops or max(
        users for users, _threads in args.configurations
    )
    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_OPS"] = str(admission_limit)
    graph_started = time.perf_counter()
    graph = nx.gnm_random_graph(args.nodes, args.edges, seed=args.seed, directed=True)
    graph_build_s = time.perf_counter() - graph_started
    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(args.configurations[0][1])
    executor = NativeGraphExecutor()
    _csr, csr_wall_s, _cache_hit = executor.csr(graph)
    executor.betweenness_centrality(graph, k=8, seed=args.seed)

    rows: list[dict[str, object]] = []
    baseline_throughput = 0.0
    for users, threads in args.configurations:
        os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(threads)
        executor.betweenness_centrality(graph, k=8, seed=args.seed)
        samples = [
            _one_batch(executor, graph, users=users, k=args.k, seed=args.seed)
            for _ in range(args.repeats)
        ]
        median = {
            key: statistics.median(sample[key] for sample in samples)
            for key in samples[0]
        }
        if not baseline_throughput:
            baseline_throughput = median["throughput_ops_s"]
        row = {
            "nodes": args.nodes,
            "edges": args.edges,
            "k": args.k,
            "users": users,
            "threads_per_operator": threads,
            "total_thread_budget": users * threads,
            "admission_limit": admission_limit,
            "admitted_thread_budget": min(users, admission_limit) * threads,
            "batch_wall_s": round(median["batch_wall_s"], 6),
            "throughput_ops_s": round(median["throughput_ops_s"], 6),
            "throughput_vs_1user": round(
                median["throughput_ops_s"] / baseline_throughput, 3
            ),
            "mean_latency_s": round(median["mean_latency_s"], 6),
            "max_latency_s": round(median["max_latency_s"], 6),
            "process_cpu_s": round(median["process_cpu_s"], 6),
            "effective_cpu_cores": round(median["effective_cpu_cores"], 3),
            "mean_native_kernel_s": round(median["mean_native_kernel_s"], 6),
            "mean_admission_wait_s": round(median["mean_admission_wait_s"], 6),
            "max_concurrent_native_execution": int(
                median["max_concurrent_native_execution"]
            ),
            "two_call_native_overlap_s": round(
                median["two_call_native_overlap_s"], 6
            ),
            "peak_rss_mb": round(median["peak_rss_mb"], 3),
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "graph_build_s": graph_build_s,
        "csr_conversion_s": csr_wall_s,
        "repeats": args.repeats,
        "omp_wait_policy": os.environ["OMP_WAIT_POLICY"],
        "omp_proc_bind": os.environ["OMP_PROC_BIND"],
        "cpu_count": os.cpu_count(),
        "admission_limit": admission_limit,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
