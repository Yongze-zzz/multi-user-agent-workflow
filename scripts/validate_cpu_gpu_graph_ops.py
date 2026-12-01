#!/usr/bin/env python3
"""Validate YiGraph CPU/CUDA PageRank and sampled Brandes semantics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aag.computing_engine.native.backend import NativeGraphExecutor


def _error(reference: dict[Any, float], actual: dict[Any, float]) -> tuple[float, float]:
    if reference.keys() != actual.keys():
        return math.inf, math.inf
    differences = [abs(float(reference[node]) - float(actual[node])) for node in reference]
    return max(differences, default=0.0), sum(differences)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--nodes", type=int, default=192)
    parser.add_argument("--probability", type=float, default=0.04)
    parser.add_argument("--betweenness-k", type=int, default=48)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(args.threads)
    executor = NativeGraphExecutor()
    rows: list[dict[str, Any]] = []
    try:
        for directed in (False, True):
            graph = nx.gnp_random_graph(
                args.nodes, args.probability, seed=args.seed, directed=directed
            )
            for normalized in (False, True):
                for endpoints in (False, True):
                    parameters = {
                        "k": args.betweenness_k,
                        "normalized": normalized,
                        "weight": None,
                        "endpoints": endpoints,
                        "seed": args.seed,
                    }
                    reference = nx.betweenness_centrality(graph, **parameters)
                    for device in ("cpu", "cuda"):
                        started = time.perf_counter()
                        result = executor.betweenness_centrality(
                            graph, device=device, **parameters
                        )
                        max_error, l1_error = _error(reference, result.value)
                        rows.append(
                            {
                                "algorithm": "betweenness_centrality",
                                "directed": directed,
                                "normalized": normalized,
                                "endpoints": endpoints,
                                "device": device,
                                "nodes": graph.number_of_nodes(),
                                "edges": graph.number_of_edges(),
                                "k": args.betweenness_k,
                                "seed": args.seed,
                                "call_wall_s": time.perf_counter() - started,
                                "max_abs_error": max_error,
                                "l1_error": l1_error,
                                "tolerance": 1e-10,
                                "passed": max_error <= 1e-10,
                                **result.metrics,
                            }
                        )

            pr_parameters = {
                "alpha": 0.9,
                "max_iter": 200,
                "tol": 1e-10,
                "weight": None,
            }
            reference = nx.pagerank(graph, **pr_parameters)
            for device in ("cpu", "cuda"):
                started = time.perf_counter()
                result = executor.pagerank(
                    graph,
                    alpha=pr_parameters["alpha"],
                    max_iter=pr_parameters["max_iter"],
                    tol=pr_parameters["tol"],
                    device=device,
                )
                max_error, l1_error = _error(reference, result.value)
                rows.append(
                    {
                        "algorithm": "pagerank",
                        "directed": directed,
                        "normalized": "N/A",
                        "endpoints": "N/A",
                        "device": device,
                        "nodes": graph.number_of_nodes(),
                        "edges": graph.number_of_edges(),
                        "k": "N/A",
                        "seed": args.seed,
                        "call_wall_s": time.perf_counter() - started,
                        "max_abs_error": max_error,
                        "l1_error": l1_error,
                        "tolerance": 1e-10,
                        "passed": max_error <= 1e-10,
                        **result.metrics,
                    }
                )
    finally:
        executor.shutdown()

    fields = sorted({field for row in rows for field in row})
    with (args.output_dir / "operator_correctness.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "configuration": vars(args),
        "cases": len(rows),
        "passed": sum(bool(row["passed"]) for row in rows),
        "failed": sum(not bool(row["passed"]) for row in rows),
        "maximum_error": max(float(row["max_abs_error"]) for row in rows),
        "all_passed": all(bool(row["passed"]) for row in rows),
        "reference": "NetworkX with identical graph, parameters, sample seed, and stop rule",
    }
    (args.output_dir / "correctness_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
