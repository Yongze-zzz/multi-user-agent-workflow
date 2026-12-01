#!/usr/bin/env python3
"""Validate compact native score results against full stable-sort references."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aag.computing_engine.native.backend import CSRGraph, NativeGraphExecutor


def stable_reference(scores: dict[Any, float], k: int) -> dict[Any, float]:
    return dict(
        list(sorted(scores.items(), key=lambda item: item[1], reverse=True))[:k]
    )


def compare(reference: dict[Any, float], actual: dict[Any, float]) -> dict[str, Any]:
    same_nodes_and_order = list(reference) == list(actual)
    maximum_error = max(
        (
            abs(reference[node] - actual[node])
            for node in reference
            if node in actual
            and math.isfinite(reference[node])
            and math.isfinite(actual[node])
        ),
        default=0.0,
    )
    return {
        "same_nodes_and_order": same_nodes_and_order,
        "maximum_score_absolute_error": maximum_error,
        "reference_items": len(reference),
        "actual_items": len(actual),
        "passed": same_nodes_and_order and maximum_error <= 1.0e-12,
    }


def validate_boundaries(executor: NativeGraphExecutor) -> dict[str, Any]:
    csr = CSRGraph.from_networkx(nx.path_graph(4, create_using=nx.DiGraph))
    scores = np.asarray([1.0, float("inf"), 3.0, 3.0], dtype=np.float64)
    expected = {
        0: [],
        2: [1, 2],
        3: [1, 2, 3],
        99: [1, 2, 3, 0],
    }
    results = {}
    for k, expected_nodes in expected.items():
        value, metrics = executor._materialize_scores(
            csr, scores, result_mode="topk", top_k=k
        )
        results[str(k)] = {
            "nodes": list(value),
            "expected_nodes": expected_nodes,
            "passed": list(value) == expected_nodes,
            "returned_items": metrics["native_returned_items"],
        }
    nan_scores = np.asarray([1.0, float("nan"), 2.0], dtype=np.float64)
    nan_value, nan_metrics = executor._materialize_scores(
        CSRGraph.from_networkx(nx.path_graph(3, create_using=nx.DiGraph)),
        nan_scores,
        result_mode="topk",
        top_k=2,
    )
    results["nan"] = {
        "returned_nodes": list(nan_value),
        "effective_mode": nan_metrics["native_result_mode_effective"],
        "fallback_reason": nan_metrics.get("native_result_fallback_reason"),
        "passed": (
            list(nan_value) == [0, 1, 2]
            and nan_metrics["native_result_mode_effective"] == "full"
        ),
    }
    empty_value, empty_metrics = executor._materialize_scores(
        CSRGraph.from_networkx(nx.DiGraph()),
        np.asarray([], dtype=np.float64),
        result_mode="topk",
        top_k=5,
    )
    results["empty"] = {
        "nodes": list(empty_value),
        "returned_items": empty_metrics["native_returned_items"],
        "passed": not empty_value and empty_metrics["native_returned_items"] == 0,
    }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nodes", type=int, default=4096)
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--betweenness-k", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    graph = nx.DiGraph()
    graph.add_nodes_from(range(args.nodes))
    for source in range(args.nodes):
        for offset in range(1, args.degree + 1):
            graph.add_edge(source, (source + offset * offset + 17 * offset) % args.nodes)

    executor = NativeGraphExecutor()
    full_bc = executor.betweenness_centrality(
        graph, k=args.betweenness_k, seed=42
    )
    compact_bc = executor.betweenness_centrality(
        graph,
        k=args.betweenness_k,
        seed=42,
        result_mode="topk",
        top_k=args.top_k,
    )
    checks: dict[str, Any] = {
        "classification": "diagnostic_reference_outside_formal_workload",
        "configuration": vars(args),
        "betweenness": compare(
            stable_reference(full_bc.value, args.top_k), compact_bc.value
        ),
        "boundaries": validate_boundaries(executor),
    }
    checks["betweenness"]["compact_metrics"] = compact_bc.metrics

    if args.cuda:
        full_pr = executor.pagerank(graph, device="cuda")
        compact_pr = executor.pagerank(
            graph, device="cuda", result_mode="topk", top_k=args.top_k
        )
        checks["pagerank_cuda"] = compare(
            stable_reference(full_pr.value, args.top_k), compact_pr.value
        )
        checks["pagerank_cuda"]["compact_metrics"] = compact_pr.metrics

    checks["passed"] = (
        checks["betweenness"]["passed"]
        and all(item["passed"] for item in checks["boundaries"].values())
        and (not args.cuda or checks["pagerank_cuda"]["passed"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(checks, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps({"passed": checks["passed"], "output": str(args.output)}))
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
