#!/usr/bin/env python3
"""Analyze and plot the grouped-resource Introduction Figure 1 experiment."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from scripts.summarize_stage_traces import read_stage_events


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "results/grouped-figure1-ctx8k-20261130"
FORMAL_REQUESTS_PER_USER = 12
CATEGORIES = ("business_llm", "graph_compute", "scheduler_probe", "queue", "other")
CATEGORY_LABELS = {
    "business_llm": "Business LLM",
    "graph_compute": "Graph compute",
    "scheduler_probe": "Scheduling / probe",
    "queue": "Queue wait",
    "other": "Other",
}
CATEGORY_COLORS = {
    "business_llm": "#4C78A8",
    "graph_compute": "#F58518",
    "scheduler_probe": "#E45756",
    "queue": "#72B7B2",
    "other": "#B8B8B8",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else 0.0


def _stdev(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.stdev(materialized) if len(materialized) > 1 else 0.0


def _interval(start: Any, end: Any, lower: int, upper: int) -> tuple[int, int] | None:
    try:
        left = max(lower, int(start))
        right = min(upper, int(end))
    except (TypeError, ValueError):
        return None
    return (left, right) if right > left else None


def _end_interval(event: dict[str, Any], lower: int, upper: int) -> tuple[int, int] | None:
    try:
        end = int(event["timestamp_ns"])
        duration = float(event["wall_s"])
    except (KeyError, TypeError, ValueError):
        return None
    return _interval(end - int(duration * 1e9), end, lower, upper)


def _latest_decision_source(
    decisions: list[dict[str, Any]], metric: dict[str, Any]
) -> str:
    metric_time = int(metric.get("timestamp_ns") or 0)
    algorithm = str(metric.get("algorithm") or metric.get("tool") or "")
    step = str(metric.get("step_id") or "")
    candidates = [
        event
        for event in decisions
        if int(event.get("timestamp_ns") or 0) <= metric_time
        and str(event.get("step_id") or "") == step
        and (
            str(event.get("algorithm") or "") in algorithm
            or algorithm in str(event.get("algorithm") or "")
        )
    ]
    if not candidates:
        return ""
    return str(max(candidates, key=lambda item: int(item["timestamp_ns"])).get("source") or "")


def _partition_request_wall(
    request: dict[str, str], events: list[dict[str, Any]]
) -> dict[str, Any]:
    """Partition request wall time into disjoint labeled intervals.

    Stages on independent DAG branches can overlap.  Rather than summing their
    durations, this function splits the measured request wall clock at every
    observed boundary and assigns each segment once.  Active execution wins
    over queueing; scheduling/probes win over ordinary business work.  The
    remaining unobserved time is explicitly retained as ``other``.
    """

    lower = int(request["submit_timestamp_ns"])
    upper = int(request["end_timestamp_ns"])
    request_id = request["request_id"]
    request_events = [event for event in events if event.get("request_id") == request_id]
    decisions = [
        event
        for event in request_events
        if event.get("stage") == "scheduler.device" and event.get("event") == "decision"
    ]
    labeled: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for event in request_events:
        stage = event.get("stage")
        if stage == "llm.provider" and event.get("event") == "end":
            interval = _end_interval(event, lower, upper)
            if interval:
                category = (
                    "scheduler_probe"
                    if event.get("operation") == "agentic_device_scheduler"
                    else "business_llm"
                )
                labeled[category].append(interval)
        elif stage == "compute.kernel_metrics" and event.get("event") == "metric":
            interval = _interval(
                event.get("native_execution_started_ns"),
                event.get("native_execution_ended_ns"),
                lower,
                upper,
            )
            if interval:
                category = (
                    "scheduler_probe"
                    if _latest_decision_source(decisions, event) == "online_probe"
                    else "graph_compute"
                )
                labeled[category].append(interval)
            try:
                wait_s = float(event.get("native_admission_wait_s") or 0.0) + float(
                    event.get("mcp_executor_queue_wait_s") or 0.0
                )
                started = int(event.get("native_execution_started_ns") or 0)
            except (TypeError, ValueError):
                wait_s = 0.0
                started = 0
            interval = _interval(started - int(wait_s * 1e9), started, lower, upper)
            if interval:
                labeled["queue"].append(interval)
        elif stage == "llm.slot" and event.get("event") == "acquired":
            interval = _interval(
                event.get("slot_requested_ns"), event.get("slot_acquired_ns"), lower, upper
            )
            if interval:
                labeled["queue"].append(interval)
        elif stage == "gpu_sharing.admission" and event.get("event") == "admit":
            interval = _interval(event.get("queued_ns"), event.get("admitted_ns"), lower, upper)
            if interval:
                labeled["queue"].append(interval)

    boundaries = {lower, upper}
    for intervals in labeled.values():
        for start, end in intervals:
            boundaries.add(start)
            boundaries.add(end)
    ordered = sorted(boundaries)
    totals_ns = {category: 0 for category in CATEGORIES}
    priority = ("scheduler_probe", "business_llm", "graph_compute", "queue")
    for start, end in zip(ordered, ordered[1:], strict=False):
        midpoint = start + (end - start) // 2
        category = "other"
        for candidate in priority:
            if any(left <= midpoint < right for left, right in labeled[candidate]):
                category = candidate
                break
        totals_ns[category] += end - start

    total_s = (upper - lower) / 1e9
    result: dict[str, Any] = {
        "request_id": request_id,
        "latency_s": total_s,
        "status": request["status"],
    }
    for category in CATEGORIES:
        result[f"{category}_s"] = totals_ns[category] / 1e9
    result["breakdown_sum_s"] = sum(result[f"{name}_s"] for name in CATEGORIES)
    result["alignment_error_s"] = result["breakdown_sum_s"] - total_s
    result["agentic_online_probe_count"] = sum(
        event.get("source") == "online_probe" for event in decisions
    )
    result["agentic_cached_count"] = sum(
        event.get("source") == "cached_mapping" for event in decisions
    )
    result["agentic_scheduler_llm_count"] = sum(
        event.get("source") == "scheduler_llm" for event in decisions
    )
    result["gust_pair_wait_attempted_count"] = sum(
        event.get("stage") == "gpu_sharing.admission"
        and event.get("event") == "admit"
        and bool(event.get("pair_wait_attempted"))
        for event in request_events
    )
    result["gust_pair_wait_satisfied_count"] = sum(
        event.get("stage") == "gpu_sharing.admission"
        and event.get("event") == "admit"
        and bool(event.get("pair_wait_satisfied"))
        for event in request_events
    )
    return result


def _load_case(case_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary = json.loads((case_dir / "case_summary.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    identities: set[tuple[str, str, str]] = set()
    for group_dir in sorted(case_dir.glob("group-*")):
        request_path = group_dir / "requests.csv"
        log_path = group_dir / "execution.log"
        if not request_path.exists() or not log_path.exists():
            continue
        requests = _read_csv(request_path)
        events = read_stage_events(log_path)
        for request in requests:
            identity = (
                request["client_slot_id"], request["session_id"], request["turn_id"]
            )
            if identity in identities:
                raise ValueError(f"duplicate request identity in {case_dir}: {identity}")
            identities.add(identity)
            breakdown = _partition_request_wall(request, events)
            breakdown.update(
                {
                    "case_id": summary["case_id"],
                    "N": int(summary["users"]),
                    "strategy": summary["strategy"],
                    "repeat": int(summary["repeat"]),
                    "placement": summary["placement"],
                    "resource_group": group_dir.name,
                    "actual_backends": request.get("actual_backends", "[]"),
                }
            )
            rows.append(breakdown)
    if summary.get("phase") == "formal":
        expected = int(summary["users"]) * FORMAL_REQUESTS_PER_USER
        if len(identities) != expected:
            raise ValueError(
                f"{case_dir.name}: expected {expected} unique formal requests "
                f"({FORMAL_REQUESTS_PER_USER}/user), found {len(identities)}"
            )
    return summary, rows


def _aggregate_formal(
    cases: list[dict[str, Any]], request_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    case_rows = [case for case in cases if case.get("phase") == "formal"]
    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for case in case_rows:
        grouped[(int(case["users"]), str(case["strategy"]))].append(case)

    request_grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in request_rows:
        if row["status"] == "success" and row["strategy"] in {
            "best-static", "agentic", "gust-style"
        }:
            request_grouped[(int(row["N"]), str(row["strategy"]))].append(row)

    result: list[dict[str, Any]] = []
    for key in sorted(grouped):
        n, strategy = key
        run_rows = grouped[key]
        requests = request_grouped[key]
        placements = sorted({str(case["placement"]) for case in run_rows})
        output: dict[str, Any] = {
            "N": n,
            "strategy": strategy,
            "actual_placement": "; ".join(placements),
            "success_count": sum(int(case["success_count"]) for case in run_rows),
            "total_count": sum(int(case["total_count"]) for case in run_rows),
            "planned_count": sum(
                int(case.get("planned_request_count") or int(case["users"]) * FORMAL_REQUESTS_PER_USER)
                for case in run_rows
            ),
            "throughput_req_min_mean": _mean(
                float(case["throughput_req_min"]) for case in run_rows
            ),
            "throughput_req_min_std": _stdev(
                float(case["throughput_req_min"]) for case in run_rows
            ),
            "latency_mean_s": _mean(float(row["latency_s"]) for row in requests),
            "effective_repeats": len(run_rows),
        }
        for category in CATEGORIES:
            output[f"{category}_mean_s"] = _mean(
                float(row[f"{category}_s"]) for row in requests
            )
        output["breakdown_sum_s"] = sum(
            output[f"{category}_mean_s"] for category in CATEGORIES
        )
        output["agentic_online_probe_count"] = sum(
            int(row["agentic_online_probe_count"]) for row in requests
        )
        output["agentic_cached_count"] = sum(
            int(row["agentic_cached_count"]) for row in requests
        )
        output["agentic_scheduler_llm_count"] = sum(
            int(row["agentic_scheduler_llm_count"]) for row in requests
        )
        output["gust_pair_wait_attempted_count"] = sum(
            int(row["gust_pair_wait_attempted_count"]) for row in requests
        )
        output["gust_pair_wait_satisfied_count"] = sum(
            int(row["gust_pair_wait_satisfied_count"]) for row in requests
        )
        result.append(output)
    return result


def _plot_figure_1a(rows: list[dict[str, Any]], output_dir: Path, ymax: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = sorted(
        (row for row in rows if row["strategy"] == "best-static"), key=lambda row: row["N"]
    )
    x = np.arange(len(selected))
    values = [row["throughput_req_min_mean"] for row in selected]
    errors = [row["throughput_req_min_std"] for row in selected]
    fig, axis = plt.subplots(figsize=(5.8, 4.2), constrained_layout=True)
    bars = axis.bar(x, values, yerr=errors, capsize=4, color="#4C78A8", width=0.58)
    axis.set_xticks(x, [str(row["N"]) for row in selected])
    axis.set_xlabel("Active users (N)")
    axis.set_ylabel("System throughput (requests/min)")
    axis.set_ylim(0, ymax)
    axis.grid(axis="y", alpha=0.25)
    for bar, row in zip(bars, selected, strict=True):
        placement = row["actual_placement"].replace("PR=", "").replace(";BC=", "/").upper()
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.025,
            placement,
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.set_title("(a) Best static placement")
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"figure1a.{suffix}", dpi=300)
    plt.close(fig)


def _plot_figure_1b(rows: list[dict[str, Any]], output_dir: Path, ymax: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policies = ("agentic", "gust-style")
    labels = {"agentic": "Agentic", "gust-style": "GUST-style"}
    users = sorted({int(row["N"]) for row in rows})
    lookup = {(int(row["N"]), str(row["strategy"])): row for row in rows}
    centers = np.arange(len(users), dtype=float)
    width = 0.34
    offsets = {policies[0]: -width / 2, policies[1]: width / 2}
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.1, 7.0), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 1.3]},
    )
    policy_colors = {"agentic": "#E45756", "gust-style": "#72B7B2"}
    for policy in policies:
        policy_rows = [lookup[(n, policy)] for n in users]
        x = centers + offsets[policy]
        top.bar(
            x,
            [row["throughput_req_min_mean"] for row in policy_rows],
            width,
            yerr=[row["throughput_req_min_std"] for row in policy_rows],
            capsize=3,
            label=labels[policy],
            color=policy_colors[policy],
        )
        cumulative = np.zeros(len(users))
        for category in CATEGORIES:
            values = np.array([row[f"{category}_mean_s"] for row in policy_rows])
            bottom.bar(
                x,
                values,
                width,
                bottom=cumulative,
                label=CATEGORY_LABELS[category] if policy == policies[0] else None,
                color=CATEGORY_COLORS[category],
                edgecolor="white",
                linewidth=0.35,
            )
            cumulative += values
    top.set_ylabel("System throughput\n(requests/min)")
    top.set_ylim(0, ymax)
    top.grid(axis="y", alpha=0.25)
    top.legend(frameon=False, ncol=2, loc="upper left")
    top.set_title("(b) Online scheduling and GPU sharing")
    bottom.set_ylabel("Mean response time (s/request)")
    bottom.set_xlabel("Active users (N)")
    bottom.set_xticks(centers, [str(n) for n in users])
    bottom.grid(axis="y", alpha=0.25)
    bottom.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"figure1b.{suffix}", dpi=300)
    plt.close(fig)


def analyze(root: Path) -> None:
    cases: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    for case_dir in sorted((root / "runs").glob("formal-*")):
        if not (case_dir / "case_summary.json").exists():
            continue
        case, requests = _load_case(case_dir)
        cases.append(case)
        request_rows.extend(requests)
    if not cases:
        raise SystemExit(f"no complete formal cases under {root / 'runs'}")
    aggregate = _aggregate_formal(cases, request_rows)
    required = {(n, strategy) for n in (1, 2, 4) for strategy in ("best-static", "agentic", "gust-style")}
    present = {(int(row["N"]), str(row["strategy"])) for row in aggregate}
    missing = required - present
    if missing:
        raise SystemExit(f"formal result matrix incomplete: {sorted(missing)}")

    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    request_fields = [
        "case_id", "N", "strategy", "repeat", "placement", "resource_group",
        "request_id", "status", "actual_backends", "latency_s",
        *(f"{category}_s" for category in CATEGORIES),
        "breakdown_sum_s", "alignment_error_s", "agentic_online_probe_count",
        "agentic_cached_count", "agentic_scheduler_llm_count",
        "gust_pair_wait_attempted_count", "gust_pair_wait_satisfied_count",
    ]
    _write_csv(root / "latency_breakdown_requests.csv", request_rows, request_fields)
    aggregate_fields = list(aggregate[0])
    _write_csv(root / "results_table.csv", aggregate, aggregate_fields)
    _write_csv(root / "figure1_source.csv", aggregate, aggregate_fields)

    ymax = max(float(row["throughput_req_min_mean"]) + float(row["throughput_req_min_std"]) for row in aggregate)
    ymax = max(1.0, math.ceil(ymax * 1.22))
    _plot_figure_1a(aggregate, figures, ymax)
    _plot_figure_1b(aggregate, figures, ymax)

    metadata = {
        "latency_breakdown_method": (
            "disjoint request-wall interval partition; scheduler/probe > business LLM > "
            "graph execution > queue > residual other; parallel intervals never summed twice"
        ),
        "formal_case_count": len(cases),
        "formal_request_count": len(request_rows),
        "formal_requests_per_user_per_repeat": FORMAL_REQUESTS_PER_USER,
        "formal_workload": "A/B/C/D independent sessions x three ordered turns",
        "throughput_definition": (
            "per repeat: 60 * successful unique requests / "
            "(last formal request end - first formal request submit)"
        ),
        "maximum_absolute_alignment_error_s": max(
            abs(float(row["alignment_error_s"])) for row in request_rows
        ),
        "throughput_ymax_shared_by_figure_1a_and_1b": ymax,
    }
    (root / "analysis_manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    analyze(args.root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
