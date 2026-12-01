#!/usr/bin/env python3
"""Build a scalable AMLSim account topology for native graph benchmarks.

AMLSim transaction CSVs contain many transfers between the same account pair.
The YiGraph native BC and PageRank calls in this benchmark are explicitly
unweighted, so their computational graph is the unique account-pair topology,
not the number of temporal transaction rows.  This module extracts the degree
sequence of an AMLSim graph and scales it with the directed configuration
model used by AMLSim itself.

The generated graph is an in-memory benchmark derivative.  It preserves the
source in/out-degree distribution and account labels, but it must not be
presented as an official pre-generated IBM AMLSim release.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AMLSimTopologyProfile:
    account_properties: tuple[dict[str, Any], ...]
    in_degree: np.ndarray
    out_degree: np.ndarray
    transaction_rows: int
    unique_account_pairs: int

    @property
    def account_count(self) -> int:
        return len(self.account_properties)


def _require_columns(
    fieldnames: list[str] | None,
    required: set[str],
    path: Path,
) -> None:
    missing = required.difference(fieldnames or ())
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")


def _label(value: object) -> int:
    return int(str(value).strip().lower() in {"1", "true", "yes", "y"})


def load_amlsim_topology_profile(
    accounts_path: Path,
    transactions_path: Path,
) -> AMLSimTopologyProfile:
    """Load account labels and the unique directed account-pair degrees."""
    accounts_path = accounts_path.expanduser().resolve()
    transactions_path = transactions_path.expanduser().resolve()
    account_properties: list[dict[str, Any]] = []
    account_to_index: dict[str, int] = {}
    with accounts_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, {"acct_id", "prior_sar_count"}, accounts_path)
        for row in reader:
            account_id = row["acct_id"].strip()
            if not account_id:
                raise ValueError(f"{accounts_path} contains an empty acct_id")
            if account_id in account_to_index:
                raise ValueError(f"duplicate AMLSim account ID: {account_id}")
            account_to_index[account_id] = len(account_properties)
            account_properties.append(
                {
                    "prior_sar_count": _label(row.get("prior_sar_count")),
                    "source_acct_id": account_id,
                    "bank_id": row.get("bank_id", ""),
                }
            )
    if not account_properties:
        raise ValueError(f"{accounts_path} contains no accounts")

    pairs: set[tuple[int, int]] = set()
    transaction_rows = 0
    with transactions_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, {"orig_acct", "bene_acct"}, transactions_path)
        for row in reader:
            transaction_rows += 1
            source_id = row["orig_acct"].strip()
            target_id = row["bene_acct"].strip()
            try:
                source = account_to_index[source_id]
                target = account_to_index[target_id]
            except KeyError as exception:
                raise ValueError(
                    f"transaction references unknown AMLSim account: {exception.args[0]}"
                ) from exception
            if source != target:
                pairs.add((source, target))
    if not pairs:
        raise ValueError(f"{transactions_path} contains no non-self account pairs")

    in_degree = np.zeros(len(account_properties), dtype=np.int64)
    out_degree = np.zeros(len(account_properties), dtype=np.int64)
    for source, target in pairs:
        out_degree[source] += 1
        in_degree[target] += 1
    return AMLSimTopologyProfile(
        account_properties=tuple(account_properties),
        in_degree=in_degree,
        out_degree=out_degree,
        transaction_rows=transaction_rows,
        unique_account_pairs=len(pairs),
    )


def _remove_self_loops(sources: np.ndarray, targets: np.ndarray) -> int:
    """Remove configuration-model self loops by deterministic target swaps."""
    self_loop_indices = np.flatnonzero(sources == targets)
    edge_count = len(sources)
    for raw_index in self_loop_indices:
        index = int(raw_index)
        if sources[index] != targets[index]:
            continue
        replacement = (index + 1) % edge_count
        while replacement != index:
            if (
                sources[index] != targets[replacement]
                and sources[replacement] != targets[index]
            ):
                targets[index], targets[replacement] = (
                    targets[replacement],
                    targets[index],
                )
                break
            replacement = (replacement + 1) % edge_count
        if replacement == index:
            raise RuntimeError("could not remove a configuration-model self loop")
    return int(np.count_nonzero(sources == targets))


def build_scaled_amlsim_graph(
    accounts_path: Path,
    transactions_path: Path,
    *,
    scale_factor: int,
    degree_multiplier: int = 1,
    seed: int = 42,
    topology_snapshot_dir: Path | None = None,
):
    """Return ``(GraphData, metadata)`` for a scaled AMLSim topology."""
    if scale_factor < 1:
        raise ValueError("scale_factor must be positive")
    if degree_multiplier < 1:
        raise ValueError("degree_multiplier must be positive")

    from aag.expert_search_engine.database.datatype import EdgeData, GraphData, VertexData

    profile = load_amlsim_topology_profile(accounts_path, transactions_path)
    vertex_count = profile.account_count * scale_factor
    in_degree = np.tile(profile.in_degree, scale_factor) * degree_multiplier
    out_degree = np.tile(profile.out_degree, scale_factor) * degree_multiplier
    if int(in_degree.sum()) != int(out_degree.sum()):
        raise RuntimeError("scaled AMLSim in/out degree sums do not match")

    sources = np.repeat(np.arange(vertex_count, dtype=np.int64), out_degree)
    targets = np.repeat(np.arange(vertex_count, dtype=np.int64), in_degree)
    rng = np.random.default_rng(seed)
    rng.shuffle(targets)
    remaining_self_loops = _remove_self_loops(sources, targets)
    if remaining_self_loops:
        raise RuntimeError(f"scaled AMLSim graph retained {remaining_self_loops} self loops")

    snapshot_manifest = {
        "format": "yigraph-indexed-edge-snapshot-v1",
        "vertex_count": vertex_count,
        "edge_count": int(len(sources)),
        "scale_factor": scale_factor,
        "degree_multiplier": degree_multiplier,
        "seed": seed,
        "directed": True,
        "multiedge": False,
        "node_id_encoding": "decimal index string",
        "source_dtype": str(sources.dtype),
        "target_dtype": str(targets.dtype),
    }
    if topology_snapshot_dir is not None:
        snapshot_dir = Path(topology_snapshot_dir).expanduser().resolve()
        manifest_path = snapshot_dir / "manifest.json"
        if snapshot_dir.exists():
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exception:
                raise RuntimeError(
                    f"invalid AMLSim topology snapshot at {snapshot_dir}"
                ) from exception
            if existing_manifest != snapshot_manifest:
                raise RuntimeError(
                    "existing AMLSim topology snapshot does not match the frozen graph "
                    f"configuration: {snapshot_dir}"
                )
            for array_name in ("sources.npy", "targets.npy"):
                if not (snapshot_dir / array_name).is_file():
                    raise RuntimeError(
                        f"AMLSim topology snapshot is missing {array_name}: {snapshot_dir}"
                    )
        else:
            snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
            temporary_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{snapshot_dir.name}.tmp-",
                    dir=snapshot_dir.parent,
                )
            )
            try:
                np.save(temporary_dir / "sources.npy", sources, allow_pickle=False)
                np.save(temporary_dir / "targets.npy", targets, allow_pickle=False)
                (temporary_dir / "manifest.json").write_text(
                    json.dumps(snapshot_manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary_dir, snapshot_dir)
            except BaseException:
                shutil.rmtree(temporary_dir, ignore_errors=True)
                raise

    base_count = profile.account_count
    vertices = [
        VertexData(
            vid=str(vertex),
            properties={
                **profile.account_properties[vertex % base_count],
                "source_shard": vertex // base_count,
            },
        )
        for vertex in range(vertex_count)
    ]
    edges = [
        EdgeData(src=str(int(source)), dst=str(int(target)))
        for source, target in zip(sources, targets, strict=True)
    ]
    graph = GraphData(vertices=vertices, edges=edges)
    metadata = {
        "profile": "amlsim_bankc_directed_configuration_model",
        "source_accounts": str(Path(accounts_path).expanduser().resolve()),
        "source_transactions": str(Path(transactions_path).expanduser().resolve()),
        "source_account_count": profile.account_count,
        "source_transaction_rows": profile.transaction_rows,
        "source_unique_account_pairs": profile.unique_account_pairs,
        "scale_factor": scale_factor,
        "degree_multiplier": degree_multiplier,
        "vertex_count": vertex_count,
        "configuration_edges": len(edges),
        "seed": seed,
        "self_loops": remaining_self_loops,
        "topology_snapshot_dir": (
            str(Path(topology_snapshot_dir).expanduser().resolve())
            if topology_snapshot_dir is not None
            else None
        ),
        "semantics": (
            "Derived AMLSim account topology for unweighted graph operators; "
            "not an official pre-generated AMLSim release"
        ),
    }
    return graph, metadata
