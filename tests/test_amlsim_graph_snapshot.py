from __future__ import annotations

import csv
import json

import networkx as nx
import numpy as np

from aag.computing_engine.networkx_server.graph_computation_processor import (
    GraphComputationProcessor,
)
from scripts.amlsim_scaled_topology import build_scaled_amlsim_graph


def _write_csv(path, fieldnames, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_compact_snapshot_preserves_scaled_topology(tmp_path) -> None:
    accounts = tmp_path / "accounts.csv"
    transactions = tmp_path / "transactions.csv"
    snapshot = tmp_path / "snapshot"
    _write_csv(
        accounts,
        ["acct_id", "prior_sar_count", "bank_id"],
        [
            {"acct_id": "a", "prior_sar_count": "0", "bank_id": "b"},
            {"acct_id": "b", "prior_sar_count": "1", "bank_id": "b"},
            {"acct_id": "c", "prior_sar_count": "0", "bank_id": "b"},
        ],
    )
    _write_csv(
        transactions,
        ["orig_acct", "bene_acct"],
        [
            {"orig_acct": "a", "bene_acct": "b"},
            {"orig_acct": "b", "bene_acct": "c"},
            {"orig_acct": "c", "bene_acct": "a"},
        ],
    )

    graph, metadata = build_scaled_amlsim_graph(
        accounts,
        transactions,
        scale_factor=2,
        degree_multiplier=1,
        seed=42,
        topology_snapshot_dir=snapshot,
    )
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    sources = np.load(snapshot / "sources.npy", mmap_mode="r", allow_pickle=False)
    targets = np.load(snapshot / "targets.npy", mmap_mode="r", allow_pickle=False)

    assert manifest["vertex_count"] == len(graph.vertices) == 6
    assert manifest["edge_count"] == len(graph.edges) == 6
    assert metadata["topology_snapshot_dir"] == str(snapshot.resolve())
    assert [
        (str(int(source)), str(int(target)))
        for source, target in zip(sources, targets, strict=True)
    ] == [(edge.src, edge.dst) for edge in graph.edges]


def test_indexed_edge_processor_preserves_string_ids_and_direction() -> None:
    sources = np.asarray([0, 1, 2], dtype=np.int64)
    targets = np.asarray([1, 2, 0], dtype=np.int64)
    processor = GraphComputationProcessor()
    graph = processor.create_graph_from_indexed_edges(
        3,
        sources,
        targets,
        directed=True,
        multiedge=False,
    )

    assert isinstance(graph, nx.DiGraph)
    assert set(graph.nodes) == {"0", "1", "2"}
    assert set(graph.edges) == {("0", "1"), ("1", "2"), ("2", "0")}
