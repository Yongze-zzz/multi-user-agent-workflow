#!/usr/bin/env python3
"""Build paired slowdown data and a dependency-aware Figure 1 timeline.

The exclusive N=1 run is the reference for every frozen (template, turn)
request.  Concurrent requests are paired only when their expected algorithms,
actual tool calls, and DAG plan checks agree.  This prevents workload drift
from being reported as scheduling slowdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import read_stage_events


def _json_list(value: str) -> tuple[str, ...]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return ()
    return tuple(str(item) for item in parsed) if isinstance(parsed, list) else ()


def _repeat_id(run_id: str) -> int:
    match = re.search(r"(?:^|[-_])r(?:ep)?(\d+)(?:[-_]|$)", run_id, re.I)
    return int(match.group(1)) if match else 1


def _dag_signature(value: str) -> tuple[tuple[str, ...], int, int]:
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError:
        return (), -1, -1
    if not isinstance(parsed, dict):
        return (), -1, -1
    steps = parsed.get("steps", {})
    algorithms = []
    if isinstance(steps, dict):
        for step in steps.values():
            if isinstance(step, dict):
                algorithms.append(str(step.get("algorithm") or step.get("task_type") or ""))
    edges = parsed.get("edges", [])
    edge_count = len(edges) if isinstance(edges, list) else -1
    return tuple(sorted(algorithms)), len(steps) if isinstance(steps, dict) else -1, edge_count


def _read_requests(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["N"] = int(row["N"])
        row["turn_id"] = int(row["turn_id"])
        row["latency_s"] = float(row["latency_s"])
        row["repeat"] = _repeat_id(row["run_id"])
        row["source_run_dir"] = str(path.parent)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.mean(materialized) if materialized else math.nan


def _stdev(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.stdev(materialized) if len(materialized) > 1 else 0.0


def build_pairs(request_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    references: dict[tuple[int, str, int], dict[str, Any]] = {}
    for row in request_rows:
        if row["N"] != 1 or row["status"] != "success":
            continue
        key = (row["repeat"], row["template_id"], row["turn_id"])
        if key in references:
            raise ValueError(f"duplicate exclusive reference for {key}")
        references[key] = row

    paired: list[dict[str, Any]] = []
    for row in request_rows:
        if row["N"] == 1 or row["status"] != "success":
            continue
        key = (row["repeat"], row["template_id"], row["turn_id"])
        reference = references.get(key)
        if reference is None:
            continue
        # Parallel DAG branches can finish in a different order without changing
        # the workload.  Preserve multiplicity but ignore callback completion order.
        expected_match = sorted(_json_list(row["expected_algorithms"])) == sorted(
            _json_list(reference["expected_algorithms"])
        )
        tool_match = sorted(_json_list(row["actual_tool_calls"])) == sorted(
            _json_list(reference["actual_tool_calls"])
        )
        plan_checks_pass = (
            row["plan_matches_expected"].lower() == "true"
            and reference["plan_matches_expected"].lower() == "true"
        )
        dag_shape_match = _dag_signature(row["dag_plan"]) == _dag_signature(
            reference["dag_plan"]
        )
        comparable = expected_match and tool_match and plan_checks_pass and dag_shape_match
        paired.append(
            {
                "repeat": row["repeat"],
                "N": row["N"],
                "template_id": row["template_id"],
                "user_type": row["user_type"],
                "turn_id": row["turn_id"],
                "exclusive_request_id": reference["request_id"],
                "concurrent_request_id": row["request_id"],
                "exclusive_latency_s": reference["latency_s"],
                "concurrent_latency_s": row["latency_s"],
                "slowdown": row["latency_s"] / reference["latency_s"],
                "expected_algorithms_match": expected_match,
                "actual_tool_calls_match": tool_match,
                "plan_checks_pass": plan_checks_pass,
                "dag_shape_match": dag_shape_match,
                "comparable": comparable,
                "exclusive_actual_tool_calls": reference["actual_tool_calls"],
                "concurrent_actual_tool_calls": row["actual_tool_calls"],
                "exclusive_backends": reference["actual_backends"],
                "concurrent_backends": row["actual_backends"],
                "exclusive_run_dir": reference["source_run_dir"],
                "concurrent_run_dir": row["source_run_dir"],
            }
        )
    return paired


def summarize_pairs(pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_repeat_groups: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in pairs:
        if row["comparable"]:
            per_repeat_groups[(int(row["N"]), int(row["repeat"]))].append(
                float(row["slowdown"])
            )
    per_repeat = [
        {
            "N": users,
            "repeat": repeat,
            "paired_requests": len(values),
            "slowdown_mean": _mean(values),
            "slowdown_stdev_within_run": _stdev(values),
            "slowdown_min": min(values),
            "slowdown_max": max(values),
        }
        for (users, repeat), values in sorted(per_repeat_groups.items())
    ]
    by_n: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in per_repeat:
        by_n[int(row["N"])].append(row)
    aggregate: list[dict[str, Any]] = []
    for users, rows in sorted(by_n.items()):
        repeat_means = [float(row["slowdown_mean"]) for row in rows]
        aggregate.append(
            {
                "N": users,
                "independent_repeats": len(rows),
                "paired_requests_total": sum(int(row["paired_requests"]) for row in rows),
                "slowdown_mean_of_run_means": _mean(repeat_means),
                "slowdown_run_to_run_stdev": _stdev(repeat_means),
                "slowdown_min_run_mean": min(repeat_means),
                "slowdown_max_run_mean": max(repeat_means),
            }
        )
    return per_repeat, aggregate


def _pair_intervals(
    events: list[Mapping[str, Any]], stage: str
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    stacks: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    intervals = []
    for event in events:
        if event.get("stage") != stage:
            continue
        key = tuple(
            str(event.get(field, ""))
            for field in ("request_id", "step_id", "algorithm", "operation", "owner")
        )
        if event.get("event") == "start":
            stacks[key].append(event)
        elif event.get("event") in {"end", "error"} and stacks[key]:
            intervals.append((stacks[key].pop(), event))
    return intervals


def build_timeline(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    events = read_stage_events(run_dir / "execution.log")
    events = [
        event
        for event in events
        if event.get("request_id") not in {"setup"}
        and "warmup" not in str(event.get("request_id", ""))
    ]
    segments: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []

    for stage, category in (
        ("request.total", "request span"),
        ("llm.plan_subqueries", "LLM planning/inference"),
        ("scheduler.llm", "scheduler LLM"),
        ("llm.queue", "LLM admission queue"),
        ("compute.tool_call", "graph tool call"),
    ):
        for started, ended in _pair_intervals(events, stage):
            start_ns, end_ns = int(started["timestamp_ns"]), int(ended["timestamp_ns"])
            if end_ns <= start_ns:
                continue
            segments.append(
                {
                    "request_id": str(ended.get("request_id", "")),
                    "step_id": str(ended.get("step_id", "")),
                    "algorithm": str(ended.get("algorithm", started.get("algorithm", ""))),
                    "category": category,
                    "device": str(
                        ended.get("selected_device", started.get("selected_device", ""))
                    ),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_s": (end_ns - start_ns) / 1e9,
                    "timing_precision": "exact_client_interval",
                }
            )

    # Native execution intervals are the authoritative CPU/GPU operator service
    # intervals.  CUDA event kernel/transfer durations remain separate metrics.
    for event in events:
        if event.get("event") != "metric" or event.get("stage") != "compute.kernel_metrics":
            continue
        start_ns = int(event.get("native_execution_started_ns") or 0)
        end_ns = int(event.get("native_execution_ended_ns") or 0)
        if end_ns <= start_ns:
            continue
        device = "cuda" if event.get("execution_backend") == "native_cuda" else "cpu"
        segments.append(
            {
                "request_id": str(event.get("request_id", "")),
                "step_id": str(event.get("step_id", "")),
                "algorithm": str(event.get("algorithm", "")),
                "category": "native graph execution",
                "device": device,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_s": (end_ns - start_ns) / 1e9,
                "timing_precision": "exact_server_interval",
            }
        )

    for event in events:
        if event.get("stage") == "dag.step" and event.get("event") in {"ready", "start", "end"}:
            markers.append(
                {
                    "request_id": str(event.get("request_id", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": str(event.get("algorithm", "")),
                    "kind": str(event.get("event")),
                    "timestamp_ns": int(event["timestamp_ns"]),
                    "predecessors": json.dumps(event.get("predecessors", [])),
                }
            )
        if event.get("stage") == "gpu_sharing.admission" and event.get("event") == "admit":
            markers.append(
                {
                    "request_id": str(event.get("request_id", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": str(event.get("algorithm", "")),
                    "kind": "gpu_admit_overlap" if event.get("opposite_active_at_start") else "gpu_admit",
                    "timestamp_ns": int(event["timestamp_ns"]),
                    "predecessors": "[]",
                }
            )
    return segments, markers


def _choose_timeline_run(root: Path) -> Path:
    candidates = []
    for path in (root / "runs").glob("*/run_summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if int(summary["N"]) > 1:
            candidates.append((int(summary["N"]), path.parent))
    if not candidates:
        raise ValueError("no concurrent run is available for Figure 1(b)")
    return max(candidates, key=lambda item: item[0])[1]


def _plot(
    output_dir: Path,
    aggregate: list[dict[str, Any]],
    timeline_segments: list[dict[str, Any]],
    timeline_markers: list[dict[str, Any]],
    timeline_run: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [0.85, 1.8]}
    )
    users = [1] + [int(row["N"]) for row in aggregate]
    means = [1.0] + [float(row["slowdown_mean_of_run_means"]) for row in aggregate]
    errors = [0.0] + [float(row["slowdown_run_to_run_stdev"]) for row in aggregate]
    left.errorbar(users, means, yerr=errors, marker="o", capsize=4, lw=2)
    left.axhline(1.0, color="0.45", ls="--", lw=1)
    left.set_xticks(users)
    left.set_xlabel("Concurrent users N")
    left.set_ylabel("Paired end-to-end slowdown")
    left.set_title("(a) Concurrent / exclusive response time")
    left.grid(alpha=0.25)

    native = [row for row in timeline_segments if row["category"] == "native graph execution"]
    llm = [row for row in timeline_segments if row["category"] in {"LLM planning/inference", "scheduler LLM"}]
    request_spans = [row for row in timeline_segments if row["category"] == "request span"]
    overlap_markers = [row for row in timeline_markers if row["kind"] == "gpu_admit_overlap"]
    if overlap_markers:
        center_ns = int(overlap_markers[0]["timestamp_ns"])
    elif native:
        center_ns = int(native[0]["start_ns"])
    else:
        center_ns = min(int(row["start_ns"]) for row in request_spans)
    window_start = center_ns - int(15e9)
    window_end = center_ns + int(45e9)
    visible = [
        row
        for row in (llm + native)
        if int(row["end_ns"]) >= window_start and int(row["start_ns"]) <= window_end
    ]
    request_ids = sorted(
        {row["request_id"] for row in visible},
        key=lambda rid: min(
            int(row["start_ns"]) for row in visible if row["request_id"] == rid
        ),
    )
    request_ids = request_ids[:10]
    lane = {request_id: index for index, request_id in enumerate(request_ids)}
    colors = {
        "LLM planning/inference": "#e76f51",
        "scheduler LLM": "#f4a261",
        "cpu": "#277da1",
        "cuda": "#7b2cbf",
    }
    origin = window_start
    for row in visible:
        if row["request_id"] not in lane:
            continue
        start = (max(int(row["start_ns"]), window_start) - origin) / 1e9
        end = (min(int(row["end_ns"]), window_end) - origin) / 1e9
        key = row["device"] if row["category"] == "native graph execution" else row["category"]
        right.barh(
            lane[row["request_id"]], end - start, left=start, height=0.62,
            color=colors.get(key, "#999999"), edgecolor="white", linewidth=0.4,
        )
        if row["category"] == "native graph execution" and end - start > 1.2:
            label = str(row["algorithm"]).replace("run_", "").replace("betweenness_centrality", "BC")
            right.text((start + end) / 2, lane[row["request_id"]], label, ha="center", va="center", fontsize=7, color="white")
    for marker in timeline_markers:
        if marker["request_id"] not in lane:
            continue
        timestamp = int(marker["timestamp_ns"])
        if not (window_start <= timestamp <= window_end):
            continue
        x = (timestamp - origin) / 1e9
        if marker["kind"] == "ready":
            right.scatter([x], [lane[marker["request_id"]]], marker="|", color="black", s=90, zorder=5)
        elif marker["kind"] == "gpu_admit_overlap":
            right.scatter([x], [lane[marker["request_id"]]], marker="*", color="#2a9d8f", s=80, zorder=6)
    right.set_yticks(list(lane.values()))
    right.set_yticklabels([request_id.replace("-req000000", "…#") for request_id in request_ids], fontsize=7)
    right.invert_yaxis()
    right.set_xlabel("Time within selected 60 s interval (s)")
    right.set_title(f"(b) Measured request timeline ({timeline_run.name})")
    right.grid(axis="x", alpha=0.2)
    right.legend(
        handles=[
            Patch(color=colors["LLM planning/inference"], label="LLM inference on shared GPU"),
            Patch(color=colors["scheduler LLM"], label="scheduler LLM"),
            Patch(color=colors["cpu"], label="CPU native operator"),
            Patch(color=colors["cuda"], label="CUDA native operator"),
            Patch(color="#2a9d8f", label="★ opposite-class active at admission"),
        ],
        loc="upper right", fontsize=7,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "figure1.png", dpi=240, bbox_inches="tight")
    fig.savefig(output_dir / "figure1.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timeline-run", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = root / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted((root / "runs").glob("*/requests.csv"))
    if not paths:
        raise SystemExit(f"no request files found under {root / 'runs'}")
    requests = [row for path in paths for row in _read_requests(path)]
    pairs = build_pairs(requests)
    per_repeat, aggregate = summarize_pairs(pairs)
    _write_csv(output_dir / "paired_requests.csv", pairs)
    _write_csv(output_dir / "slowdown_per_repeat.csv", per_repeat)
    _write_csv(output_dir / "figure1a_data.csv", aggregate)

    timeline_run = args.timeline_run.resolve() if args.timeline_run else _choose_timeline_run(root)
    timeline_segments, timeline_markers = build_timeline(timeline_run)
    _write_csv(output_dir / "figure1b_timeline_segments.csv", timeline_segments)
    _write_csv(output_dir / "figure1b_timeline_markers.csv", timeline_markers)
    _plot(output_dir, aggregate, timeline_segments, timeline_markers, timeline_run)

    comparable = sum(bool(row["comparable"]) for row in pairs)
    report = [
        "# Paired CPU–GPU scheduling baseline",
        "",
        f"- Exclusive/concurrent paired requests: {comparable}/{len(pairs)} comparable.",
        "- Slowdown is concurrent end-to-end latency divided by the same frozen template/turn in its exclusive run.",
        "- Error bars in Figure 1(a) are run-to-run standard deviation; zero means only one independent repeat was available.",
        f"- Figure 1(b) uses measured intervals from `{timeline_run}`; native execution uses server start/end timestamps.",
        "- A star is an admission-time overlap observation, not proof of a scheduling speedup.",
        "",
        "| N | repeats | pairs | mean slowdown | run-to-run SD |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        report.append(
            f"| {row['N']} | {row['independent_repeats']} | {row['paired_requests_total']} | "
            f"{row['slowdown_mean_of_run_means']:.3f} | {row['slowdown_run_to_run_stdev']:.3f} |"
        )
    (output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (output_dir / "analysis.json").write_text(
        json.dumps(
            {
                "paired_requests": pairs,
                "per_repeat": per_repeat,
                "aggregate": aggregate,
                "timeline_run": str(timeline_run),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
