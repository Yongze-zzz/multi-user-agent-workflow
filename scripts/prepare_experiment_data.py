#!/usr/bin/env python3
"""Prepare every local data artifact required by the multi-user experiment."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.amlsim_scaled_topology import build_scaled_amlsim_graph
from scripts.continuous_multi_user_workload import write_frozen_workload
from scripts.prepare_amlsim_bank_c import OFFICIAL_ARCHIVE_SHA256, prepare_bank_c


def build_parser() -> argparse.ArgumentParser:
    default_assets = Path(
        os.environ.get(
            "YIGRAPH_EXPERIMENT_ASSETS",
            PROJECT_ROOT / ".experiment-assets",
        )
    ).expanduser()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=default_assets)
    parser.add_argument("--scale-factor", type=int, default=100)
    parser.add_argument("--degree-multiplier", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--bc-k", type=int, default=512)
    parser.add_argument(
        "--force-csv",
        action="store_true",
        help="replace previously adapted Bank C CSV files",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if min(
        args.scale_factor,
        args.degree_multiplier,
        args.top_k,
        args.bc_k,
    ) <= 0:
        raise SystemExit("scale, degree multiplier, top-k, and bc-k must be positive")

    assets = args.assets.expanduser().resolve()
    graph_dir = assets / "amlsim-bankc" / "graph"
    snapshot_dir = assets / "graph-snapshot"
    workload_path = assets / "workload.json"
    assets.mkdir(parents=True, exist_ok=True)

    bank_manifest = prepare_bank_c(
        args.archive.expanduser().resolve(),
        graph_dir,
        expected_sha256=OFFICIAL_ARCHIVE_SHA256,
        overwrite=args.force_csv,
    )
    workload = write_frozen_workload(
        workload_path,
        top_k=args.top_k,
        bc_k=args.bc_k,
    )
    graph, graph_metadata = build_scaled_amlsim_graph(
        graph_dir / "accounts.csv",
        graph_dir / "transactions.csv",
        scale_factor=args.scale_factor,
        degree_multiplier=args.degree_multiplier,
        seed=args.seed,
        topology_snapshot_dir=snapshot_dir,
    )
    del graph
    gc.collect()

    summary = {
        "assets": str(assets),
        "bank_manifest": bank_manifest.get("manifest_path"),
        "workload": str(workload_path),
        "workload_sha256": workload.get("sha256"),
        "snapshot": str(snapshot_dir),
        "vertices": graph_metadata["vertex_count"],
        "edges": graph_metadata["configuration_edges"],
        "scale_factor": args.scale_factor,
        "degree_multiplier": args.degree_multiplier,
        "seed": args.seed,
        "top_k": args.top_k,
        "bc_k": args.bc_k,
    }
    (assets / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
