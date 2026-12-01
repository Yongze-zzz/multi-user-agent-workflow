#!/usr/bin/env python3
"""Profile fixed-budget CPU concurrency and native CPU/GPU placement on AMLSim."""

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
from typing import Any

import networkx as nx
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aag.computing_engine.native.backend import NativeGraphExecutor
from scripts.amlsim_scaled_topology import build_scaled_amlsim_graph
from scripts.run_natural_language_native_stress import DEFAULT_AMLSIM_BANKC_ROOT


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _candidates(value: str) -> list[tuple[int, int]]:
    parsed = []
    for item in value.split(","):
        workers, threads = item.strip().split(":", 1)
        parsed.append((_positive_int(workers), _positive_int(threads)))
    if not parsed:
        raise argparse.ArgumentTypeError("at least one J:P candidate is required")
    return parsed


def _as_row(metrics: dict[str, Any]) -> dict[str, Any]:
    keep = {
        "execution_backend",
        "device",
        "native_threads",
        "native_kernel_wall_s",
        "native_service_wall_s",
        "native_admission_wait_s",
        "native_execution_started_ns",
        "native_execution_ended_ns",
        "native_worker_pid",
        "native_worker_tid",
        "native_worker_thread",
        "native_iterations",
        "native_returned_items",
        "native_result_conversion_wall_s",
        "native_topk_selection_wall_s",
        "native_topk_location",
        "gpu_kernel_ms",
        "gpu_graph_h2d_ms",
        "gpu_graph_h2d_bytes",
        "gpu_result_d2h_ms",
        "gpu_result_d2h_bytes",
        "gpu_result_d2h_reduced",
        "native_library",
    }
    return {key: metrics.get(key) for key in sorted(keep)}


def _max_overlap(intervals: list[tuple[int, int]]) -> int:
    events = []
    for started, ended in intervals:
        events.extend(((started, 1), (ended, -1)))
    active = maximum = 0
    for _timestamp, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta
        maximum = max(maximum, active)
    return maximum


def _run_cpu_candidate(
    graph: nx.DiGraph,
    *,
    workers: int,
    threads: int,
    ready_jobs: int,
    bc_k: int,
    top_k: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_OPS"] = str(workers)
    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS"] = "1"
    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(threads)
    executor = NativeGraphExecutor()
    try:
        executor.betweenness_centrality(
            graph, k=min(8, bc_k), seed=seed, result_mode="topk", top_k=top_k
        )
        barrier = threading.Barrier(ready_jobs)

        def invoke(index: int) -> dict[str, Any]:
            barrier.wait()
            submitted_ns = time.time_ns()
            started = time.perf_counter()
            result = executor.betweenness_centrality(
                graph,
                k=bc_k,
                normalized=True,
                weight=None,
                endpoints=False,
                seed=seed + index,
                result_mode="topk",
                top_k=top_k,
            )
            return {
                "job_index": index,
                "submitted_ns": submitted_ns,
                "call_wall_s": time.perf_counter() - started,
                **_as_row(result.metrics),
            }

        process = psutil.Process()
        rss_before = process.memory_info().rss
        batch_started = time.perf_counter()
        cpu_started = time.process_time()
        with ThreadPoolExecutor(max_workers=ready_jobs) as pool:
            jobs = list(pool.map(invoke, range(ready_jobs)))
        cpu_s = time.process_time() - cpu_started
        batch_wall_s = time.perf_counter() - batch_started
        rss_after = process.memory_info().rss
        intervals = [
            (
                int(job["native_execution_started_ns"]),
                int(job["native_execution_ended_ns"]),
            )
            for job in jobs
        ]
        row = {
            "cpu_workers_J": workers,
            "threads_per_job_P": threads,
            "cpu_thread_budget_C": workers * threads,
            "ready_jobs": ready_jobs,
            "completed_jobs": len(jobs),
            "batch_wall_s": batch_wall_s,
            "throughput_ops_s": len(jobs) / batch_wall_s,
            "mean_completion_s": statistics.mean(float(job["call_wall_s"]) for job in jobs),
            "mean_service_s": statistics.mean(
                float(job["native_service_wall_s"]) for job in jobs
            ),
            "mean_queue_wait_s": statistics.mean(
                float(job["native_admission_wait_s"]) for job in jobs
            ),
            "max_queue_wait_s": max(float(job["native_admission_wait_s"]) for job in jobs),
            "process_cpu_s": cpu_s,
            "effective_cpu_cores": cpu_s / batch_wall_s,
            "max_concurrent_execution": _max_overlap(intervals),
            "unique_worker_tids": len({job["native_worker_tid"] for job in jobs}),
            "rss_before_mib": rss_before / 2**20,
            "rss_after_mib": rss_after / 2**20,
            "actual_thread_teams": sorted({int(job["native_threads"]) for job in jobs}),
        }
        return row, jobs
    finally:
        executor.shutdown()


def _choose_cpu(rows: list[dict[str, Any]], near_tie_fraction: float) -> dict[str, Any]:
    best_throughput = max(float(row["throughput_ops_s"]) for row in rows)
    eligible = [
        row
        for row in rows
        if float(row["throughput_ops_s"]) >= best_throughput * (1.0 - near_tie_fraction)
    ]
    return min(eligible, key=lambda row: float(row["mean_completion_s"]))


def _profile_operator(
    executor: NativeGraphExecutor,
    graph: nx.DiGraph,
    *,
    algorithm: str,
    device: str,
    repeats: int,
    bc_k: int,
    top_k: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[Any, float]]:
    rows = []
    last: dict[Any, float] = {}
    for repetition in range(1, repeats + 1):
        started = time.perf_counter()
        if algorithm == "betweenness_centrality":
            result = executor.betweenness_centrality(
                graph,
                k=bc_k,
                normalized=True,
                weight=None,
                endpoints=False,
                seed=seed,
                device=device,
                result_mode="topk",
                top_k=top_k,
            )
        else:
            result = executor.pagerank(
                graph,
                alpha=0.85,
                max_iter=100,
                tol=1e-6,
                device=device,
                result_mode="topk",
                top_k=top_k,
            )
        wall_s = time.perf_counter() - started
        last = result.value
        rows.append(
            {
                "algorithm": algorithm,
                "implementation": result.metrics.get("execution_backend"),
                "device": device,
                "support": "supported",
                "limitation": "",
                "repetition": repetition,
                "call_wall_s": wall_s,
                "returned_items": len(result.value),
                **_as_row(result.metrics),
            }
        )
    return rows, last


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidates", type=_candidates, default=[(1, 32), (2, 16), (4, 8)])
    parser.add_argument("--ready-jobs", type=_positive_int, default=4)
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--top-k", type=_positive_int, default=10)
    parser.add_argument("--betweenness-k", type=_positive_int, default=512)
    parser.add_argument("--amlsim-accounts", type=Path, default=DEFAULT_AMLSIM_BANKC_ROOT / "accounts.csv")
    parser.add_argument("--amlsim-transactions", type=Path, default=DEFAULT_AMLSIM_BANKC_ROOT / "transactions.csv")
    parser.add_argument("--amlsim-scale-factor", type=_positive_int, default=100)
    parser.add_argument("--amlsim-degree-multiplier", type=_positive_int, default=2)
    parser.add_argument("--near-tie-fraction", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        {
            "OMP_WAIT_POLICY": "PASSIVE",
            "OMP_PROC_BIND": "false",
            "OMP_DYNAMIC": "FALSE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "YIGRAPH_NATIVE_ASSUME_IMMUTABLE_GRAPH": "1",
        }
    )
    graph_data, graph_metadata = build_scaled_amlsim_graph(
        args.amlsim_accounts,
        args.amlsim_transactions,
        scale_factor=args.amlsim_scale_factor,
        degree_multiplier=args.amlsim_degree_multiplier,
        seed=args.seed,
    )
    graph = nx.DiGraph()
    graph.add_nodes_from(vertex.vid for vertex in graph_data.vertices)
    graph.add_edges_from((edge.src, edge.dst) for edge in graph_data.edges)
    graph_metadata["networkx_vertex_count"] = graph.number_of_nodes()
    graph_metadata["networkx_edge_count"] = graph.number_of_edges()
    del graph_data

    cpu_rows = []
    cpu_jobs = []
    for workers, threads in args.candidates:
        row, jobs = _run_cpu_candidate(
            graph,
            workers=workers,
            threads=threads,
            ready_jobs=args.ready_jobs,
            bc_k=args.betweenness_k,
            top_k=args.top_k,
            seed=args.seed,
        )
        cpu_rows.append(row)
        cpu_jobs.extend(
            {"cpu_workers_J": workers, "threads_per_job_P": threads, **job}
            for job in jobs
        )
        print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
    chosen = _choose_cpu(cpu_rows, args.near_tie_fraction)

    for filename, rows in (
        ("cpu_budget_precheck.csv", cpu_rows),
        ("cpu_budget_jobs.csv", cpu_jobs),
    ):
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_OPS"] = str(chosen["cpu_workers_J"])
    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS"] = "1"
    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(chosen["threads_per_job_P"])
    executor = NativeGraphExecutor()
    try:
        # Warm both libraries and graph conversion outside repetitions.
        executor.betweenness_centrality(
            graph, k=8, seed=args.seed, result_mode="topk", top_k=args.top_k
        )
        executor.betweenness_centrality(
            graph, k=8, seed=args.seed, device="cuda",
            result_mode="topk", top_k=args.top_k
        )
        executor.pagerank(graph, device="cpu", result_mode="topk", top_k=args.top_k)
        executor.pagerank(graph, device="cuda", result_mode="topk", top_k=args.top_k)
        operator_rows = []
        bc_rows, bc_topk = _profile_operator(
            executor,
            graph,
            algorithm="betweenness_centrality",
            device="cpu",
            repeats=args.repeats,
            bc_k=args.betweenness_k,
            top_k=args.top_k,
            seed=args.seed,
        )
        gpu_bc_rows, gpu_bc_topk = _profile_operator(
            executor,
            graph,
            algorithm="betweenness_centrality",
            device="cuda",
            repeats=args.repeats,
            bc_k=args.betweenness_k,
            top_k=args.top_k,
            seed=args.seed,
        )
        cpu_pr_rows, cpu_pr_topk = _profile_operator(
            executor,
            graph,
            algorithm="pagerank",
            device="cpu",
            repeats=args.repeats,
            bc_k=args.betweenness_k,
            top_k=args.top_k,
            seed=args.seed,
        )
        gpu_pr_rows, gpu_pr_topk = _profile_operator(
            executor,
            graph,
            algorithm="pagerank",
            device="cuda",
            repeats=args.repeats,
            bc_k=args.betweenness_k,
            top_k=args.top_k,
            seed=args.seed,
        )
        operator_rows.extend(bc_rows + gpu_bc_rows + cpu_pr_rows + gpu_pr_rows)
        fields = sorted({key for row in operator_rows for key in row})
        with (args.output_dir / "operator_device_profile.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(operator_rows)
        # Full-score references are intentionally outside all performance rows.
        bc_full = executor.betweenness_centrality(
            graph,
            k=args.betweenness_k,
            normalized=True,
            weight=None,
            endpoints=False,
            seed=args.seed,
            result_mode="full",
        ).value
        gpu_bc_full = executor.betweenness_centrality(
            graph,
            k=args.betweenness_k,
            normalized=True,
            weight=None,
            endpoints=False,
            seed=args.seed,
            device="cuda",
            result_mode="full",
        ).value
        cpu_pr_full = executor.pagerank(
            graph,
            alpha=0.85,
            max_iter=100,
            tol=1e-6,
            device="cpu",
            result_mode="full",
        ).value
        gpu_pr_full = executor.pagerank(
            graph,
            alpha=0.85,
            max_iter=100,
            tol=1e-6,
            device="cuda",
            result_mode="full",
        ).value
        bc_reference = dict(
            sorted(bc_full.items(), key=lambda item: item[1], reverse=True)[: args.top_k]
        )
        cpu_pr_reference = dict(
            sorted(cpu_pr_full.items(), key=lambda item: item[1], reverse=True)[: args.top_k]
        )
        gpu_pr_reference = dict(
            sorted(gpu_pr_full.items(), key=lambda item: item[1], reverse=True)[: args.top_k]
        )
        full_score_max_abs_error = max(
            abs(float(cpu_pr_full[node]) - float(gpu_pr_full[node]))
            for node in cpu_pr_full
        )
        full_score_l1_error = sum(
            abs(float(cpu_pr_full[node]) - float(gpu_pr_full[node]))
            for node in cpu_pr_full
        )
        correctness = {
            "reference_calls_excluded_from_performance": True,
            "betweenness_topk_ids_match_full_stable_sort": list(bc_topk)
            == list(bc_reference),
            "betweenness_topk_max_abs_score_error": max(
                (
                    abs(float(bc_topk[node]) - float(bc_reference[node]))
                    for node in bc_topk.keys() & bc_reference.keys()
                ),
                default=None,
            ),
            "betweenness_topk_scores_match_at_1e_12": all(
                abs(float(bc_topk[node]) - float(bc_reference[node])) <= 1e-12
                for node in bc_topk.keys() & bc_reference.keys()
            )
            and len(bc_topk.keys() & bc_reference.keys()) == args.top_k,
            "betweenness_cpu_gpu_topk_ids_equal": list(bc_topk) == list(gpu_bc_topk),
            "betweenness_cpu_gpu_full_max_abs_error": max(
                abs(float(bc_full[node]) - float(gpu_bc_full[node]))
                for node in bc_full
            ),
            "betweenness_cpu_gpu_full_l1_error": sum(
                abs(float(bc_full[node]) - float(gpu_bc_full[node]))
                for node in bc_full
            ),
            "pagerank_cpu_topk_matches_full_stable_sort": list(cpu_pr_topk.items())
            == list(cpu_pr_reference.items()),
            "pagerank_gpu_topk_matches_full_stable_sort": list(gpu_pr_topk.items())
            == list(gpu_pr_reference.items()),
            "pagerank_cpu_gpu_topk_ids_equal": list(cpu_pr_topk) == list(gpu_pr_topk),
            "pagerank_cpu_gpu_topk_max_abs_error": max(
                (
                    abs(float(cpu_pr_topk[node]) - float(gpu_pr_topk[node]))
                    for node in cpu_pr_topk.keys() & gpu_pr_topk.keys()
                ),
                default=None,
            ),
            "cpu_topk": list(cpu_pr_topk.items()),
            "gpu_topk": list(gpu_pr_topk.items()),
            "betweenness_compact_topk": list(bc_topk.items()),
            "betweenness_gpu_compact_topk": list(gpu_bc_topk.items()),
            "betweenness_full_reference_topk": list(bc_reference.items()),
            "pagerank_full_score_max_abs_error": full_score_max_abs_error,
            "pagerank_full_score_l1_error": full_score_l1_error,
            "full_score_count": len(cpu_pr_full),
            "scope": "full-score CPU/CUDA comparison and Top-K reference sorting",
        }
    finally:
        executor.shutdown()

    cpu_pr_median = statistics.median(float(row["call_wall_s"]) for row in cpu_pr_rows)
    gpu_pr_median = statistics.median(float(row["call_wall_s"]) for row in gpu_pr_rows)
    cpu_bc_median = statistics.median(float(row["call_wall_s"]) for row in bc_rows)
    gpu_bc_median = statistics.median(float(row["call_wall_s"]) for row in gpu_bc_rows)
    mapping = {
        "cpu_budget_C": int(chosen["cpu_thread_budget_C"]),
        "cpu_workers_J": int(chosen["cpu_workers_J"]),
        "threads_per_job_P": int(chosen["threads_per_job_P"]),
        "selection_rule": (
            "highest four-job throughput; candidates within 3% are resolved by "
            "lower mean completion time"
        ),
        "betweenness_centrality": {
            "device": "cuda" if gpu_bc_median < cpu_bc_median else "cpu",
            "cpu_median_call_wall_s": cpu_bc_median,
            "cuda_median_call_wall_s": gpu_bc_median,
            "reason": "lower same-input-position end-to-end operator call wall time",
        },
        "pagerank": {
            "device": "cuda" if gpu_pr_median < cpu_pr_median else "cpu",
            "cpu_median_call_wall_s": cpu_pr_median,
            "cuda_median_call_wall_s": gpu_pr_median,
            "reason": "lower resident-graph end-to-end operator call wall time",
        },
        "static_mapping_not_global_optimum": True,
    }
    (args.output_dir / "device_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "correctness.json").write_text(
        json.dumps(correctness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "precheck_manifest.json").write_text(
        json.dumps(
            {
                "graph": graph_metadata,
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "candidates": args.candidates,
                "chosen": chosen,
                "mapping": mapping,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"chosen": chosen, "mapping": mapping}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
