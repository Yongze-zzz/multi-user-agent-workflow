#!/usr/bin/env python3
"""Measure native graph-kernel speedup and effective CPU-core utilization."""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aag.computing_engine.native.backend import NativeGraphExecutor


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _thread_counts(value: str) -> list[int]:
    values = [_positive_int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one thread count is required")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=_positive_int, default=4000)
    parser.add_argument("--edges", type=_positive_int, default=32000)
    parser.add_argument("--k", type=_positive_int, default=512)
    parser.add_argument("--threads", type=_thread_counts, default=[1, 2, 4, 8, 16])
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--undirected", action="store_true")
    parser.add_argument(
        "--networkx-baseline",
        action="store_true",
        help="also time the original single-threaded NetworkX implementation",
    )
    parser.add_argument("--output", type=Path, help="optional CSV output path")
    return parser


def _measure(callable_) -> tuple[float, float]:
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    callable_()
    return time.perf_counter() - wall_started, time.process_time() - cpu_started


def main() -> int:
    args = _parser().parse_args()
    if args.k > args.nodes:
        raise SystemExit("--k cannot exceed --nodes")
    # Prevent completed OpenMP teams from busy-spinning between short kernels;
    # otherwise process CPU time can include post-kernel wait activity.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    graph = nx.gnm_random_graph(
        args.nodes,
        args.edges,
        seed=args.seed,
        directed=not args.undirected,
    )

    # Build the library and CSR outside the measured region. The production
    # response exposes those one-time costs separately.
    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(args.threads[0])
    executor = NativeGraphExecutor()
    executor.betweenness_centrality(
        graph,
        k=min(args.k, 8),
        seed=args.seed,
        weight=None,
    )

    rows: list[dict[str, object]] = []
    single_thread_wall: float | None = None
    for threads in args.threads:
        os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(threads)
        timings = [
            _measure(
                lambda: executor.betweenness_centrality(
                    graph,
                    k=args.k,
                    seed=args.seed,
                    weight=None,
                )
            )
            for _ in range(args.repeats)
        ]
        wall = statistics.median(item[0] for item in timings)
        cpu = statistics.median(item[1] for item in timings)
        if single_thread_wall is None:
            single_thread_wall = wall
        speedup = single_thread_wall / wall
        rows.append(
            {
                "backend": "native_cpu_openmp",
                "threads": threads,
                "wall_s": round(wall, 6),
                "process_cpu_s": round(cpu, 6),
                "effective_cpu_cores": round(cpu / wall, 3),
                "speedup_vs_native_1t": round(speedup, 3),
                "parallel_efficiency": round(speedup / threads, 3),
            }
        )

    if args.networkx_baseline:
        wall, cpu = _measure(
            lambda: nx.betweenness_centrality(
                graph,
                k=args.k,
                seed=args.seed,
                weight=None,
            )
        )
        rows.append(
            {
                "backend": "networkx_python",
                "threads": 1,
                "wall_s": round(wall, 6),
                "process_cpu_s": round(cpu, 6),
                "effective_cpu_cores": round(cpu / wall, 3),
                "speedup_vs_native_1t": round(single_thread_wall / wall, 3),
                "parallel_efficiency": round(single_thread_wall / wall, 3),
            }
        )

    fieldnames = list(rows[0])
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as output:
            file_writer = csv.DictWriter(output, fieldnames=fieldnames)
            file_writer.writeheader()
            file_writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
