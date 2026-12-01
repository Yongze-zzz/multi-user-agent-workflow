#!/usr/bin/env python3
"""Stress YiGraph native betweenness across graph sizes and CPU threads."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import sys
import threading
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


def _sizes(value: str) -> list[tuple[int, int]]:
    result = []
    for item in value.split(","):
        nodes, edges = item.strip().split(":", 1)
        result.append((_positive_int(nodes), _positive_int(edges)))
    if not result:
        raise argparse.ArgumentTypeError("at least one nodes:edges size is required")
    return result


def _threads(value: str) -> list[int]:
    result = [_positive_int(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("at least one thread count is required")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=_sizes,
        default=[
            (4_000, 32_000),
            (16_000, 128_000),
            (64_000, 512_000),
            (128_000, 1_024_000),
        ],
    )
    parser.add_argument("--k", type=_positive_int, default=512)
    parser.add_argument("--size-threads", type=_positive_int, default=16)
    parser.add_argument("--thread-sweep", type=_threads, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--undirected", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/native_graph_stress"),
    )
    return parser


def _rss_bytes() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


class _PeakRss:
    def __init__(self):
        self.peak = _rss_bytes()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(0.005):
            self.peak = max(self.peak, _rss_bytes())

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc_info):
        self.peak = max(self.peak, _rss_bytes())
        self._stop.set()
        self._thread.join()


def _kernel_sample(
    executor: NativeGraphExecutor,
    graph: nx.Graph,
    *,
    k: int,
    seed: int,
) -> dict[str, float | int]:
    wall_started = time.perf_counter()
    cpu_started = time.process_time()
    with _PeakRss() as memory:
        result = executor.betweenness_centrality(
            graph,
            k=k,
            seed=seed,
            weight=None,
        )
    wall_s = time.perf_counter() - wall_started
    cpu_s = time.process_time() - cpu_started
    return {
        "wall_s": wall_s,
        "process_cpu_s": cpu_s,
        "effective_cpu_cores": cpu_s / wall_s,
        "peak_rss_mb": memory.peak / (1024 * 1024),
        "native_threads": int(result.metrics["native_threads"]),
    }


def _median_samples(samples: list[dict[str, float | int]]) -> dict[str, float | int]:
    return {
        key: statistics.median(float(sample[key]) for sample in samples)
        for key in samples[0]
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parser().parse_args()
    if any(args.k > nodes for nodes, _edges in args.sizes):
        raise SystemExit("--k cannot exceed any graph's node count")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "spread")
    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(args.size_threads)
    executor = NativeGraphExecutor()
    executor.betweenness_centrality(nx.path_graph(16), k=8, seed=args.seed)

    size_rows: list[dict[str, object]] = []
    largest_graph: nx.Graph | None = None
    for nodes, edges in args.sizes:
        largest_graph = None
        executor.clear_graph_cache()
        gc.collect()
        graph_started = time.perf_counter()
        graph = nx.gnm_random_graph(
            nodes,
            edges,
            seed=args.seed,
            directed=not args.undirected,
        )
        graph_build_s = time.perf_counter() - graph_started
        rss_after_graph_mb = _rss_bytes() / (1024 * 1024)
        _csr, csr_wall_s, _cache_hit = executor.csr(graph)
        rss_after_csr_mb = _rss_bytes() / (1024 * 1024)
        samples = [
            _kernel_sample(executor, graph, k=args.k, seed=args.seed)
            for _ in range(args.repeats)
        ]
        median = _median_samples(samples)
        size_rows.append(
            {
                "nodes": nodes,
                "edges": edges,
                "k": args.k,
                "threads": args.size_threads,
                "graph_build_s": round(graph_build_s, 6),
                "csr_conversion_s": round(csr_wall_s, 6),
                "kernel_wall_s": round(float(median["wall_s"]), 6),
                "process_cpu_s": round(float(median["process_cpu_s"]), 6),
                "effective_cpu_cores": round(float(median["effective_cpu_cores"]), 3),
                "rss_after_graph_mb": round(rss_after_graph_mb, 3),
                "rss_after_csr_mb": round(rss_after_csr_mb, 3),
                "peak_kernel_rss_mb": round(float(median["peak_rss_mb"]), 3),
            }
        )
        largest_graph = graph
        print(json.dumps(size_rows[-1], sort_keys=True), flush=True)

    assert largest_graph is not None
    thread_rows: list[dict[str, object]] = []
    single_thread_wall = 0.0
    largest_nodes, largest_edges = args.sizes[-1]
    for threads in args.thread_sweep:
        os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(threads)
        samples = [
            _kernel_sample(executor, largest_graph, k=args.k, seed=args.seed)
            for _ in range(args.repeats)
        ]
        median = _median_samples(samples)
        wall_s = float(median["wall_s"])
        if not single_thread_wall:
            single_thread_wall = wall_s
        speedup = single_thread_wall / wall_s
        thread_rows.append(
            {
                "nodes": largest_nodes,
                "edges": largest_edges,
                "k": args.k,
                "threads": threads,
                "kernel_wall_s": round(wall_s, 6),
                "process_cpu_s": round(float(median["process_cpu_s"]), 6),
                "effective_cpu_cores": round(float(median["effective_cpu_cores"]), 3),
                "speedup": round(speedup, 3),
                "parallel_efficiency": round(speedup / threads, 3),
                "peak_kernel_rss_mb": round(float(median["peak_rss_mb"]), 3),
            }
        )
        print(json.dumps(thread_rows[-1], sort_keys=True), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "size_scaling.csv", size_rows)
    _write_csv(args.output_dir / "thread_scaling.csv", thread_rows)
    (args.output_dir / "configuration.json").write_text(
        json.dumps(
            {
                "sizes": args.sizes,
                "k": args.k,
                "size_threads": args.size_threads,
                "thread_sweep": args.thread_sweep,
                "repeats": args.repeats,
                "directed": not args.undirected,
                "omp_wait_policy": os.environ["OMP_WAIT_POLICY"],
                "omp_places": os.environ["OMP_PLACES"],
                "omp_proc_bind": os.environ["OMP_PROC_BIND"],
                "cpu_count": os.cpu_count(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
