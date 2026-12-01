#!/usr/bin/env python3
"""Analyze the paired N=1/N=4 CPU-GPU placement and policy audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import read_stage_events


RUN_PATTERN = re.compile(r"^(?P<configuration>.+)-r(?P<repeat>\d+)-N(?P<N>\d+)$")
STATIC_CONFIGURATIONS = ("static-cc", "static-cg", "static-gc", "static-gg")
FORMAL_CONFIGURATIONS = {
    *STATIC_CONFIGURATIONS,
    "agentic",
    "gust-cg",
    "gust-gc",
    "gust-gg",
    "combined",
}
PLACEMENT_FOR_CONFIGURATION = {
    "static-cc": "PR=cpu;BC=cpu",
    "static-cg": "PR=cpu;BC=cuda",
    "static-gc": "PR=cuda;BC=cpu",
    "static-gg": "PR=cuda;BC=cuda",
    "gust-cg": "PR=cpu;BC=cuda",
    "gust-gc": "PR=cuda;BC=cpu",
    "gust-gg": "PR=cuda;BC=cuda",
}
GUST_BASELINE = {
    "gust-cg": "static-cg",
    "gust-gc": "static-gc",
    "gust-gg": "static-gg",
}


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.mean(materialized) if materialized else math.nan


def _stdev(values: Iterable[float]) -> float:
    materialized = list(values)
    return statistics.stdev(materialized) if len(materialized) > 1 else 0.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _run_identity(run_dir: Path) -> tuple[str, int, int]:
    match = RUN_PATTERN.match(run_dir.name)
    if not match:
        raise ValueError(f"unexpected run directory name: {run_dir.name}")
    return (
        match.group("configuration"),
        int(match.group("repeat")),
        int(match.group("N")),
    )


def _normalize_algorithm(value: Any) -> str:
    algorithm = str(value or "")
    return algorithm.removeprefix("run_")


def _pair_intervals(
    events: list[Mapping[str, Any]], stage: str
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    stacks: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    intervals: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    fields = ("request_id", "step_id", "algorithm", "operation", "owner")
    for event in events:
        if event.get("stage") != stage:
            continue
        key = tuple(str(event.get(field, "")) for field in fields)
        if event.get("event") == "start":
            stacks[key].append(event)
        elif event.get("event") in {"end", "error"} and stacks[key]:
            intervals.append((stacks[key].pop(), event))
    return intervals


def collect(root: Path) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
]:
    requests: list[dict[str, Any]] = []
    operators: list[dict[str, Any]] = []
    policy_events: list[dict[str, Any]] = []
    events_by_run: dict[str, list[dict[str, Any]]] = {}

    for summary_path in sorted((root / "runs").glob("*/run_summary.json")):
        run_dir = summary_path.parent
        # Diagnostic smokes and preserved invalid/partial runs live beside the
        # formal data on purpose.  They are evidence, not repetitions, and must
        # never be silently folded into the paper tables.
        try:
            configuration, repeat, users = _run_identity(run_dir)
        except ValueError:
            continue
        if configuration not in FORMAL_CONFIGURATIONS:
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        request_rows = _read_csv(run_dir / "requests.csv")
        events = read_stage_events(run_dir / "execution.log")
        events_by_run[run_dir.name] = events
        placement_by_request: dict[str, list[str]] = defaultdict(list)

        for event in events:
            request_id = str(event.get("request_id") or "")
            if not request_id or "warmup" in request_id or request_id == "setup":
                continue
            if (
                event.get("event") == "metric"
                and event.get("stage") == "compute.kernel_metrics"
            ):
                algorithm = _normalize_algorithm(event.get("algorithm"))
                device = str(event.get("device") or "")
                placement_by_request[request_id].append(f"{algorithm}={device}")
                operators.append(
                    {
                        "run_id": run_dir.name,
                        "configuration": configuration,
                        "repeat": repeat,
                        "N": users,
                        "request_id": request_id,
                        "step_id": event.get("step_id"),
                        "algorithm": algorithm,
                        "device": device,
                        "execution_backend": event.get("execution_backend"),
                        "native_execution_started_ns": event.get(
                            "native_execution_started_ns"
                        ),
                        "native_execution_ended_ns": event.get(
                            "native_execution_ended_ns"
                        ),
                        "native_service_wall_s": event.get("native_service_wall_s"),
                        "native_admission_wait_s": event.get(
                            "native_admission_wait_s"
                        ),
                        "gpu_graph_h2d_ms": event.get("gpu_graph_h2d_ms"),
                        "gpu_kernel_ms": event.get("gpu_kernel_ms"),
                        "gpu_result_d2h_ms": event.get("gpu_result_d2h_ms"),
                        "gpu_graph_h2d_bytes": event.get("gpu_graph_h2d_bytes"),
                        "gpu_result_d2h_bytes": event.get("gpu_result_d2h_bytes"),
                        "gpu_result_d2h_reduced": event.get(
                            "gpu_result_d2h_reduced"
                        ),
                        "native_threads": event.get("native_threads"),
                        "native_worker_tid": event.get("native_worker_tid"),
                        "timestamp_ns": event.get("timestamp_ns"),
                    }
                )
            if event.get("stage") in {
                "scheduler.device",
                "llm.slot",
                "llm.provider",
                "gpu_sharing.admission",
            }:
                policy_events.append(
                    {
                        "run_id": run_dir.name,
                        "configuration": configuration,
                        "repeat": repeat,
                        "N": users,
                        **event,
                    }
                )

        for row in request_rows:
            request_id = row["request_id"]
            requests.append(
                {
                    **row,
                    "configuration": configuration,
                    "repeat": repeat,
                    "N": users,
                    "latency_s": float(row["latency_s"]),
                    "success": row["status"] == "success",
                    "comparable": (
                        row["status"] == "success"
                        and _bool(row.get("plan_matches_expected"))
                    ),
                    "actual_placement": ";".join(
                        sorted(placement_by_request.get(request_id, []))
                    ),
                    "source_run_dir": str(run_dir),
                    "run_configuration": json.dumps(
                        summary.get("configuration", {}), sort_keys=True
                    ),
                }
            )

    return requests, operators, policy_events, events_by_run


def build_agentic_decision_breakdown(
    events_by_run: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Decompose each scheduler-LLM call without summing overlapping calls."""
    rows: list[dict[str, Any]] = []
    for run_id, events in sorted(events_by_run.items()):
        configuration, repeat, users = _run_identity(Path(run_id))
        if configuration not in {"agentic", "combined"}:
            continue
        scheduler_intervals = _pair_intervals(events, "scheduler.llm")
        provider_intervals = _pair_intervals(events, "llm.provider")
        business_provider_intervals = [
            (started, ended)
            for started, ended in provider_intervals
            if started.get("operation") != "agentic_device_scheduler"
        ]
        for started, ended in scheduler_intervals:
            start_ns = int(started.get("timestamp_ns") or 0)
            end_ns = int(ended.get("timestamp_ns") or 0)
            request_id = str(started.get("request_id") or "")
            step_id = str(started.get("step_id") or "")
            algorithm = _normalize_algorithm(started.get("algorithm"))
            matching = [
                event
                for event in events
                if start_ns <= int(event.get("timestamp_ns") or 0) <= end_ns
                and str(event.get("request_id") or "") == request_id
                and str(event.get("step_id") or "") == step_id
            ]
            acquired = next(
                (
                    event
                    for event in matching
                    if event.get("stage") == "llm.slot"
                    and event.get("event") == "acquired"
                    and event.get("operation") == "agentic_device_scheduler"
                ),
                {},
            )
            released = next(
                (
                    event
                    for event in matching
                    if event.get("stage") == "llm.slot"
                    and event.get("event") == "released"
                    and event.get("operation") == "agentic_device_scheduler"
                ),
                {},
            )
            matching_providers = [
                (provider_start, provider_end)
                for provider_start, provider_end in provider_intervals
                if provider_start.get("operation") == "agentic_device_scheduler"
                and str(provider_start.get("request_id") or "") == request_id
                and str(provider_start.get("step_id") or "") == step_id
                and start_ns
                <= int(provider_start.get("timestamp_ns") or 0)
                <= end_ns
            ]
            provider_wall_s = sum(
                (
                    int(provider_end.get("timestamp_ns") or 0)
                    - int(provider_start.get("timestamp_ns") or 0)
                )
                / 1e9
                for provider_start, provider_end in matching_providers
            )
            usage = next(
                (
                    event
                    for event in matching
                    if event.get("stage") == "llm.usage"
                    and event.get("event") == "metric"
                ),
                {},
            )
            decision = next(
                (
                    event
                    for event in events
                    if end_ns
                    <= int(event.get("timestamp_ns") or 0)
                    <= end_ns + 2_000_000_000
                    and event.get("stage") == "scheduler.device"
                    and event.get("event") == "decision"
                    and str(event.get("request_id") or "") == request_id
                    and str(event.get("step_id") or "") == step_id
                ),
                {},
            )
            tool_start = next(
                (
                    event
                    for event in events
                    if end_ns
                    <= int(event.get("timestamp_ns") or 0)
                    <= end_ns + 2_000_000_000
                    and event.get("stage") == "compute.tool_call"
                    and event.get("event") == "start"
                    and str(event.get("request_id") or "") == request_id
                    and str(event.get("step_id") or "") == step_id
                ),
                {},
            )
            requested_ns = int(acquired.get("slot_requested_ns") or 0)
            acquired_ns = int(acquired.get("slot_acquired_ns") or 0)
            released_ns = int(released.get("slot_released_ns") or 0)
            queue_s = float(acquired.get("slot_queue_wait_s") or 0.0)
            scheduler_wall_s = (end_ns - start_ns) / 1e9
            active_business_at_request = sum(
                int(provider_start.get("timestamp_ns") or 0)
                <= requested_ns
                < int(provider_end.get("timestamp_ns") or 0)
                for provider_start, provider_end in business_provider_intervals
            )
            rows.append(
                {
                    "run_id": run_id,
                    "configuration": configuration,
                    "repeat": repeat,
                    "N": users,
                    "request_id": request_id,
                    "step_id": step_id,
                    "algorithm": algorithm,
                    "scheduler_started_ns": start_ns,
                    "slot_requested_ns": requested_ns or None,
                    "slot_acquired_ns": acquired_ns or None,
                    "provider_started_ns": (
                        int(matching_providers[0][0].get("timestamp_ns") or 0)
                        if matching_providers
                        else None
                    ),
                    "provider_ended_ns": (
                        int(matching_providers[-1][1].get("timestamp_ns") or 0)
                        if matching_providers
                        else None
                    ),
                    "slot_released_ns": released_ns or None,
                    "scheduler_ended_ns": end_ns,
                    "slot_queue_wait_s": queue_s,
                    "provider_wall_s": provider_wall_s,
                    "scheduler_wall_s": scheduler_wall_s,
                    "python_parse_trace_boundary_s": max(
                        0.0, scheduler_wall_s - queue_s - provider_wall_s
                    ),
                    "provider_attempts": len(matching_providers),
                    "retry_count": max(0, len(matching_providers) - 1),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "prompt_eval_duration_s": (
                        float(usage.get("prompt_eval_duration_ns") or 0) / 1e9
                    ),
                    "eval_duration_s": (
                        float(usage.get("eval_duration_ns") or 0) / 1e9
                    ),
                    "business_provider_calls_active_when_slot_requested": (
                        active_business_at_request
                    ),
                    "selected_device": decision.get("device"),
                    "decision_source": decision.get("source"),
                    "decision_to_tool_submit_s": (
                        (
                            int(tool_start.get("timestamp_ns") or 0) - end_ns
                        )
                        / 1e9
                        if tool_start
                        else None
                    ),
                    "shared_business_scheduler_reasoner_slots": True,
                    "timing_note": (
                        "rows may overlap across PR/BC; do not sum them as one "
                        "request critical path"
                    ),
                }
            )
    return rows


def summarize_runs(
    requests: list[dict[str, Any]],
    policy_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in requests:
        grouped[(row["configuration"], row["repeat"], row["N"])].append(row)

    policy_grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for event in policy_events:
        policy_grouped[(event["configuration"], event["repeat"], event["N"])].append(
            event
        )

    rows: list[dict[str, Any]] = []
    for key, items in sorted(grouped.items()):
        configuration, repeat, users = key
        comparable = [item for item in items if item["comparable"]]
        latencies = [item["latency_s"] for item in comparable]
        events = policy_grouped.get(key, [])
        decisions = [
            event
            for event in events
            if event.get("stage") == "scheduler.device"
            and event.get("event") == "decision"
        ]
        scheduler_llm_ends = [
            event
            for event in events
            if event.get("stage") == "llm.provider"
            and event.get("event") == "end"
            and event.get("operation") == "agentic_device_scheduler"
        ]
        admissions = [
            event
            for event in events
            if event.get("stage") == "gpu_sharing.admission"
            and event.get("event") == "admit"
        ]
        decision_sources = Counter(str(event.get("source")) for event in decisions)
        policy_actions = Counter(str(event.get("policy_action")) for event in admissions)
        rows.append(
            {
                "configuration": configuration,
                "repeat": repeat,
                "N": users,
                "success_count": sum(item["success"] for item in items),
                "comparable_success_count": len(comparable),
                "total_count": len(items),
                "mean_e2e_s": _mean(latencies),
                "stdev_e2e_within_run_s": _stdev(latencies),
                "min_e2e_s": min(latencies) if latencies else math.nan,
                "max_e2e_s": max(latencies) if latencies else math.nan,
                "actual_placements": json.dumps(
                    sorted({item["actual_placement"] for item in comparable}),
                    ensure_ascii=False,
                ),
                "decision_source_counts": json.dumps(
                    decision_sources, sort_keys=True
                ),
                "scheduler_llm_calls": len(scheduler_llm_ends),
                "scheduler_llm_provider_s": sum(
                    float(event.get("wall_s") or 0.0) for event in scheduler_llm_ends
                ),
                "gust_admissions": len(admissions),
                "gust_overlap_at_start": sum(
                    bool(event.get("opposite_active_at_start")) for event in admissions
                ),
                "gust_admission_wait_s": sum(
                    float(event.get("admission_wait_s") or 0.0) for event in admissions
                ),
                "gust_policy_action_counts": json.dumps(policy_actions, sort_keys=True),
            }
        )
    return rows


def aggregate_configurations(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        if int(row["comparable_success_count"]) == int(row["total_count"]):
            grouped[(row["configuration"], row["N"])].append(row)

    aggregate: list[dict[str, Any]] = []
    for (configuration, users), rows in sorted(grouped.items()):
        means = [float(row["mean_e2e_s"]) for row in rows]
        aggregate.append(
            {
                "configuration": configuration,
                "N": users,
                "independent_repeats": len(rows),
                "requests_total": sum(int(row["total_count"]) for row in rows),
                "mean_e2e_s": _mean(means),
                "run_to_run_stdev_s": _stdev(means),
                "min_run_mean_s": min(means),
                "max_run_mean_s": max(means),
                "all_success": all(
                    int(row["success_count"]) == int(row["total_count"])
                    for row in rows
                ),
            }
        )
    return aggregate


def best_static_by_n(aggregate: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for users in (1, 4):
        candidates = [
            row
            for row in aggregate
            if row["configuration"] in STATIC_CONFIGURATIONS
            and int(row["N"]) == users
            and int(row["independent_repeats"]) >= 3
        ]
        if candidates:
            result[users] = min(candidates, key=lambda row: float(row["mean_e2e_s"]))
    return result


def build_ablation(
    aggregate: list[dict[str, Any]], best: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    lookup = {
        (row["configuration"], int(row["N"])): row for row in aggregate
    }
    rows: list[dict[str, Any]] = []
    for row in aggregate:
        configuration = row["configuration"]
        users = int(row["N"])
        if configuration in STATIC_CONFIGURATIONS or users not in best:
            continue
        best_row = best[users]
        mean = float(row["mean_e2e_s"])
        best_mean = float(best_row["mean_e2e_s"])
        same_placement_configuration = GUST_BASELINE.get(configuration)
        same_placement = lookup.get((same_placement_configuration, users))
        agentic = lookup.get(("agentic", users)) if configuration == "combined" else None
        rows.append(
            {
                "N": users,
                "configuration": configuration,
                "actual_or_declared_placement": PLACEMENT_FOR_CONFIGURATION.get(
                    configuration, "online"
                ),
                "mean_e2e_s": mean,
                "run_to_run_stdev_s": row["run_to_run_stdev_s"],
                "success_count": row["requests_total"] if row["all_success"] else "see runs",
                "total_count": row["requests_total"],
                "best_static_configuration": best_row["configuration"],
                "best_static_mean_e2e_s": best_mean,
                "benefit_vs_best_static_pct": 100.0 * (best_mean - mean) / best_mean,
                "same_placement_off_configuration": same_placement_configuration,
                "same_placement_off_mean_e2e_s": (
                    same_placement["mean_e2e_s"] if same_placement else None
                ),
                "gust_benefit_same_placement_pct": (
                    100.0
                    * (float(same_placement["mean_e2e_s"]) - mean)
                    / float(same_placement["mean_e2e_s"])
                    if same_placement
                    else None
                ),
                "increment_vs_agentic_pct": (
                    100.0 * (float(agentic["mean_e2e_s"]) - mean)
                    / float(agentic["mean_e2e_s"])
                    if agentic
                    else None
                ),
            }
        )
    return sorted(rows, key=lambda row: (row["N"], row["configuration"]))


def build_paired_requests(
    requests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    lookup: dict[tuple[str, int, int, str, str], dict[str, Any]] = {}
    for row in requests:
        if not row["comparable"]:
            continue
        key = (
            row["configuration"],
            row["repeat"],
            row["N"],
            row["template_id"],
            row["turn_id"],
        )
        lookup[key] = row
    paired: list[dict[str, Any]] = []
    configurations = sorted({row["configuration"] for row in requests})
    for configuration in configurations:
        for repeat in (1, 2, 3):
            for template_id in ("A1", "B1", "C1", "D1"):
                for turn_id in ("1", "2", "3"):
                    exclusive = lookup.get(
                        (configuration, repeat, 1, template_id, turn_id)
                    )
                    concurrent = lookup.get(
                        (configuration, repeat, 4, template_id, turn_id)
                    )
                    if not exclusive or not concurrent:
                        continue
                    paired.append(
                        {
                            "configuration": configuration,
                            "repeat": repeat,
                            "template_id": template_id,
                            "turn_id": turn_id,
                            "exclusive_request_id": exclusive["request_id"],
                            "concurrent_request_id": concurrent["request_id"],
                            "exclusive_latency_s": exclusive["latency_s"],
                            "concurrent_latency_s": concurrent["latency_s"],
                            "slowdown": concurrent["latency_s"]
                            / exclusive["latency_s"],
                            "exclusive_actual_placement": exclusive[
                                "actual_placement"
                            ],
                            "concurrent_actual_placement": concurrent[
                                "actual_placement"
                            ],
                        }
                    )
    return paired


def build_static_placement_effects(
    aggregate: list[dict[str, Any]], best: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Summarize the two placement/concurrency comparisons requested by the audit."""
    if 1 not in best or 4 not in best:
        return []
    lookup = {
        (str(row["configuration"]), int(row["N"])): row for row in aggregate
    }
    exclusive_best = str(best[1]["configuration"])
    concurrent_best = str(best[4]["configuration"])
    n1 = lookup.get((exclusive_best, 1))
    n4_same = lookup.get((exclusive_best, 4))
    n4_best = lookup.get((concurrent_best, 4))
    rows: list[dict[str, Any]] = []
    if n1 and n4_same:
        n1_mean = float(n1["mean_e2e_s"])
        n4_same_mean = float(n4_same["mean_e2e_s"])
        rows.append(
            {
                "comparison": "concurrency_slowdown_holding_N1_best_placement",
                "from_N": 1,
                "to_N": 4,
                "from_configuration": exclusive_best,
                "to_configuration": exclusive_best,
                "from_mean_e2e_s": n1_mean,
                "to_mean_e2e_s": n4_same_mean,
                "absolute_change_s": n4_same_mean - n1_mean,
                "relative_change_pct": 100.0
                * (n4_same_mean - n1_mean)
                / n1_mean,
                "ratio": n4_same_mean / n1_mean,
            }
        )
    if n4_same and n4_best:
        n4_same_mean = float(n4_same["mean_e2e_s"])
        n4_best_mean = float(n4_best["mean_e2e_s"])
        rows.append(
            {
                "comparison": "N4_replacement_value_vs_N1_best_placement",
                "from_N": 4,
                "to_N": 4,
                "from_configuration": exclusive_best,
                "to_configuration": concurrent_best,
                "from_mean_e2e_s": n4_same_mean,
                "to_mean_e2e_s": n4_best_mean,
                "absolute_change_s": n4_best_mean - n4_same_mean,
                "relative_change_pct": 100.0
                * (n4_best_mean - n4_same_mean)
                / n4_same_mean,
                "latency_recovered_pct": 100.0
                * (n4_same_mean - n4_best_mean)
                / n4_same_mean,
            }
        )
    return rows


def _timeline_segments(
    run_id: str, events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    filtered = [
        event
        for event in events
        if event.get("request_id") != "setup"
        and "warmup" not in str(event.get("request_id") or "")
    ]
    segments: list[dict[str, Any]] = []
    for stage, category in (
        ("request.total", "request"),
        ("llm.provider", "LLM provider (host interval)"),
        ("scheduler.llm", "Agentic decision"),
        ("compute.tool_call", "graph tool call"),
    ):
        for started, ended in _pair_intervals(filtered, stage):
            start_ns = int(started.get("timestamp_ns") or 0)
            end_ns = int(ended.get("timestamp_ns") or 0)
            if end_ns <= start_ns:
                continue
            segments.append(
                {
                    "run_id": run_id,
                    "request_id": str(ended.get("request_id") or ""),
                    "step_id": str(ended.get("step_id") or ""),
                    "algorithm": _normalize_algorithm(
                        ended.get("algorithm", started.get("algorithm"))
                    ),
                    "category": category,
                    "device": str(
                        ended.get("selected_device", started.get("selected_device", ""))
                    ),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_s": (end_ns - start_ns) / 1e9,
                    "precision": "host_interval",
                }
            )
    for event in filtered:
        if (
            event.get("stage") == "compute.kernel_metrics"
            and event.get("event") == "metric"
        ):
            start_ns = int(event.get("native_execution_started_ns") or 0)
            end_ns = int(event.get("native_execution_ended_ns") or 0)
            if end_ns <= start_ns:
                continue
            segments.append(
                {
                    "run_id": run_id,
                    "request_id": str(event.get("request_id") or ""),
                    "step_id": str(event.get("step_id") or ""),
                    "algorithm": _normalize_algorithm(event.get("algorithm")),
                    "category": "native graph service",
                    "device": str(event.get("device") or ""),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_s": (end_ns - start_ns) / 1e9,
                    "precision": "exact_native_host_interval",
                }
            )
    return segments


def plot_timelines(
    root: Path,
    best: dict[int, dict[str, Any]],
    events_by_run: dict[str, list[dict[str, Any]]],
) -> None:
    if not best:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "request": "#d9d9d9",
        "LLM provider (host interval)": "#4c78a8",
        "Agentic decision": "#b279a2",
        "graph tool call": "#f2cf5b",
        "native graph service": "#e45756",
    }
    for users, best_row in sorted(best.items()):
        configuration = str(best_row["configuration"])
        candidate_ids = [
            run_id
            for run_id in events_by_run
            if run_id.startswith(f"{configuration}-r1-N{users}")
        ]
        if not candidate_ids:
            continue
        run_id = candidate_ids[0]
        segments = _timeline_segments(run_id, events_by_run[run_id])
        if not segments:
            continue
        _write_csv(root / f"timeline_N{users}_segments.csv", segments)
        request_ids = sorted(
            {segment["request_id"] for segment in segments if segment["request_id"]}
        )
        request_index = {request_id: index for index, request_id in enumerate(request_ids)}
        origin_ns = min(int(segment["start_ns"]) for segment in segments)
        figure, axis = plt.subplots(
            figsize=(16, max(4.5, 0.48 * len(request_ids) + 1.8))
        )
        for segment in sorted(segments, key=lambda item: item["category"] == "request"):
            y = request_index[segment["request_id"]]
            start = (int(segment["start_ns"]) - origin_ns) / 1e9
            width = float(segment["duration_s"])
            height = 0.62 if segment["category"] == "request" else 0.36
            axis.barh(
                y,
                width,
                left=start,
                height=height,
                color=colors[segment["category"]],
                edgecolor="none",
                alpha=0.48 if segment["category"] == "request" else 0.9,
                label=segment["category"],
            )
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        axis.legend(unique.values(), unique.keys(), loc="upper right")
        axis.set_yticks(range(len(request_ids)))
        axis.set_yticklabels([request_id.split("-slot", 1)[-1] for request_id in request_ids])
        axis.set_xlabel("Seconds from first measured request submission")
        axis.set_ylabel("Request")
        axis.set_title(
            f"N={users}, best fixed placement {configuration}, repeat 1\n"
            "LLM bars are provider HTTP host intervals; native bars are exact service intervals"
        )
        axis.grid(axis="x", alpha=0.2)
        figure.tight_layout()
        figure.savefig(root / f"timeline_N{users}.png", dpi=180)
        figure.savefig(root / f"timeline_N{users}.svg")
        plt.close(figure)


def write_report(
    root: Path,
    run_rows: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    best: dict[int, dict[str, Any]],
    ablation: list[dict[str, Any]],
) -> None:
    completed = len(run_rows)
    lines = [
        "# CPU–GPU 调度审计实验结果",
        "",
        f"已完成独立运行：{completed}。主表只纳入状态成功且 DAG 工具集合与冻结模板一致的请求。",
        "",
        "## 最佳固定放置",
        "",
    ]
    if not best:
        lines.append("静态矩阵尚未完成 3 次重复，不能选择最佳配置。")
    else:
        lines.extend(
            [
                "| N | 最佳配置 | 平均端到端延迟(s) | 轮间标准差(s) |",
                "|---:|---|---:|---:|",
            ]
        )
        for users, row in sorted(best.items()):
            lines.append(
                f"| {users} | {row['configuration']} | "
                f"{float(row['mean_e2e_s']):.6f} | "
                f"{float(row['run_to_run_stdev_s']):.6f} |"
            )
    lines.extend(["", "## 策略消融", ""])
    if not ablation:
        lines.append("消融矩阵尚未完成。")
    else:
        lines.extend(
            [
                "| N | 配置 | 平均延迟(s) | 相对最佳固定配置收益 |",
                "|---:|---|---:|---:|",
            ]
        )
        for row in ablation:
            lines.append(
                f"| {row['N']} | {row['configuration']} | "
                f"{float(row['mean_e2e_s']):.6f} | "
                f"{float(row['benefit_vs_best_static_pct']):+.2f}% |"
            )
    lines.extend(
        [
            "",
            "完整逐运行、逐请求、算子和策略事件分别见 "
            "`run_performance.csv`、`requests_all.csv`、`operator_events.csv`、"
            "`policy_events.csv`。GUST 的 LLM 条带只代表可观测的 HTTP provider "
            "host 区间，不冒充 Ollama 内部 kernel 时间线。",
            "",
        ]
    )
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    requests, operators, policy_events, events_by_run = collect(root)
    run_rows = summarize_runs(requests, policy_events)
    aggregate = aggregate_configurations(run_rows)
    best = best_static_by_n(aggregate)
    ablation = build_ablation(aggregate, best)
    paired = build_paired_requests(requests)
    agentic_breakdown = build_agentic_decision_breakdown(events_by_run)
    static_effects = build_static_placement_effects(aggregate, best)

    _write_csv(root / "requests_all.csv", requests)
    _write_csv(root / "operator_events.csv", operators)
    _write_csv(root / "policy_events.csv", policy_events)
    _write_csv(root / "run_performance.csv", run_rows)
    _write_csv(root / "configuration_summary.csv", aggregate)
    _write_csv(root / "fixed_placement_results.csv", [
        row for row in aggregate if row["configuration"] in STATIC_CONFIGURATIONS
    ])
    _write_csv(root / "policy_ablation.csv", ablation)
    _write_csv(root / "paired_concurrency_slowdown.csv", paired)
    _write_csv(root / "agentic_decision_breakdown.csv", agentic_breakdown)
    _write_csv(root / "static_placement_effects.csv", static_effects)
    try:
        plot_timelines(root, best, events_by_run)
        (root / "plot_status.txt").write_text(
            "timeline plots generated\n", encoding="utf-8"
        )
    except ModuleNotFoundError as exc:
        # The experiment virtualenv intentionally contains only runtime
        # dependencies on some hosts.  Do not discard the CSV/report outputs
        # merely because the optional plotting environment is absent; the
        # analyzer can be rerun with a Python that provides matplotlib.
        if exc.name != "matplotlib":
            raise
        (root / "plot_status.txt").write_text(
            "timeline plots skipped: matplotlib is not installed in this "
            "Python environment\n",
            encoding="utf-8",
        )
    write_report(root, run_rows, aggregate, best, ablation)

    summary = {
        "completed_runs": len(run_rows),
        "completed_configurations": sorted(
            {row["configuration"] for row in run_rows}
        ),
        "best_static_by_N": best,
        "formal_static_complete": len(best) == 2,
        "ablation_rows": len(ablation),
    }
    (root / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
