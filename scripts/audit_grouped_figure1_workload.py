#!/usr/bin/env python3
"""Audit existing grouped Figure 1 batches under the 12-requests/user definition."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "results/grouped-figure1-ctx8k-20261130"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/grouped-figure1-n4-minimal-diagnostics-20261130/workload-audit"
)
REQUESTS_PER_USER = 12
SESSIONS_PER_USER = 4
TURNS = {"1", "2", "3"}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def read_requests(case_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(case_dir.glob("group-*/requests.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def audit_case(case_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary = json.loads((case_dir / "case_summary.json").read_text())
    records = read_requests(case_dir)
    unique: dict[tuple[str, str, str], dict[str, str]] = {}
    duplicates = 0
    for record in records:
        key = (record["client_slot_id"], record["session_id"], record["turn_id"])
        if key in unique:
            duplicates += 1
        else:
            unique[key] = record
    records = list(unique.values())
    by_user: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        by_user[record["client_slot_id"]].append(record)

    user_rows: list[dict[str, Any]] = []
    for user_id, user_records in sorted(by_user.items(), key=lambda item: int(item[0])):
        sessions: dict[str, list[dict[str, str]]] = defaultdict(list)
        for record in user_records:
            sessions[record["session_id"]].append(record)
        structurally_complete = 0
        successfully_complete = 0
        for session_records in sessions.values():
            turn_ids = {record["turn_id"] for record in session_records}
            if turn_ids == TURNS:
                structurally_complete += 1
                if all(record["status"] == "success" for record in session_records):
                    successfully_complete += 1
        user_types = sorted({record["user_type"] for record in user_records})
        user_rows.append({
            "case_id": summary["case_id"],
            "N": int(summary["users"]),
            "user_id": user_id,
            "unique_request_count": len(user_records),
            "success_count": sum(record["status"] == "success" for record in user_records),
            "session_count": len(sessions),
            "structurally_complete_sessions": structurally_complete,
            "successfully_complete_sessions": successfully_complete,
            "user_types": ",".join(user_types),
            "matches_12_request_definition": (
                len(user_records) == REQUESTS_PER_USER
                and structurally_complete == SESSIONS_PER_USER
                and user_types == ["A", "B", "C", "D"]
            ),
        })

    first_submit = min(int(record["submit_timestamp_ns"]) for record in records)
    last_end = max(int(record["end_timestamp_ns"]) for record in records)
    wall_s = (last_end - first_submit) / 1e9
    successes = sum(record["status"] == "success" for record in records)
    throughput = 60.0 * successes / wall_s
    batch = {
        "case_id": summary["case_id"],
        "phase": summary["phase"],
        "N": int(summary["users"]),
        "raw_record_count": len(read_requests(case_dir)),
        "unique_request_count": len(records),
        "expected_request_count": int(summary["users"]) * REQUESTS_PER_USER,
        "success_count": successes,
        "duplicate_identity_count": duplicates,
        "batch_wall_s_recomputed": wall_s,
        "throughput_req_min_recomputed": throughput,
        "throughput_req_min_recorded": float(summary["throughput_req_min"]),
        "throughput_absolute_delta": abs(throughput - float(summary["throughput_req_min"])),
        "all_users_match_12_request_definition": (
            len(user_rows) == int(summary["users"])
            and all(row["matches_12_request_definition"] for row in user_rows)
        ),
        "paper_reusable_for_static_selection": (
            summary["phase"] == "precheck"
            and len(records) == int(summary["users"]) * REQUESTS_PER_USER
            and successes == len(records)
            and duplicates == 0
            and all(row["matches_12_request_definition"] for row in user_rows)
        ),
    }
    return batch, user_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manual-case", default="precheck-static-cg-N2")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    batches: list[dict[str, Any]] = []
    users: list[dict[str, Any]] = []
    for case_dir in sorted((args.source.resolve() / "runs").iterdir()):
        if not (case_dir / "case_summary.json").exists():
            continue
        batch, user_rows = audit_case(case_dir)
        batches.append(batch)
        users.extend(user_rows)
    write_csv(output / "existing_batches_audit.csv", batches)
    write_csv(output / "existing_users_audit.csv", users)
    manual = next(row for row in batches if row["case_id"] == args.manual_case)
    (output / "manual_recompute.json").write_text(
        json.dumps({
            "formula": "60 * successful unique requests / (max(end) - min(submit))",
            **manual,
            "matches_recorded_within_1e-12": manual["throughput_absolute_delta"] < 1e-12,
        }, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "definition": {
            "requests_per_user": REQUESTS_PER_USER,
            "sessions_per_user": SESSIONS_PER_USER,
            "turns_per_session": 3,
            "session_types": ["A", "B", "C", "D"],
        },
        "cases": len(batches),
        "reusable_static_prechecks": [
            row["case_id"] for row in batches if row["paper_reusable_for_static_selection"]
        ],
        "nonmatching_batches": [
            row["case_id"] for row in batches
            if not row["all_users_match_12_request_definition"]
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
