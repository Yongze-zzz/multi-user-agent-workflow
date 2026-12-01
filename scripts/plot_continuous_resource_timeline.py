#!/usr/bin/env python3
"""Plot validation request lanes, per-core CPU samples, GPUs, and native queues."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import read_stage_events


def _pair_intervals(events: list[dict[str, Any]], request_ids: set[str]) -> list[dict[str, Any]]:
    starts: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    intervals = []
    wanted = {
        "request.total",
        "llm.route_query",
        "llm.plan_subqueries",
        "llm.generate_numeric_code",
        "llm.generate_final_answer",
        "workflow.plan_dag",
        "workflow.execute_dag",
        "compute.tool_call",
    }
    for event in events:
        request_id = str(event.get("request_id") or "")
        stage = str(event.get("stage") or "")
        if request_id not in request_ids or stage not in wanted:
            continue
        key = (
            request_id,
            stage,
            str(event.get("step_id") or ""),
            str(event.get("algorithm") or ""),
            str(event.get("operation") or ""),
        )
        if event.get("event") == "start":
            starts[key].append(event)
        elif event.get("event") in {"end", "error"} and starts[key]:
            start = starts[key].pop(0)
            intervals.append(
                {
                    "request_id": request_id,
                    "stage": stage,
                    "algorithm": event.get("algorithm") or start.get("algorithm") or "",
                    "started_ns": int(start["timestamp_ns"]),
                    "ended_ns": int(event["timestamp_ns"]),
                }
            )
    return intervals


def _resources(path: Path) -> list[dict[str, Any]]:
    samples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("record_type") != "sample":
                continue
            timestamp = datetime.fromisoformat(record["timestamp_utc"])
            record["timestamp_ns"] = int(timestamp.timestamp() * 1e9)
            samples.append(record)
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--external-resources", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    with (args.run_dir / "requests.csv").open(newline="", encoding="utf-8") as handle:
        requests = list(csv.DictReader(handle))
    request_ids = {row["request_id"] for row in requests}
    events = read_stage_events(args.run_dir / "execution.log")
    intervals = _pair_intervals(events, request_ids)
    metrics = [
        event
        for event in events
        if event.get("event") == "metric"
        and event.get("stage") == "compute.kernel_metrics"
        and str(event.get("request_id") or "") in request_ids
        and event.get("native_execution_started_ns")
    ]
    operator_resources = {}
    for metric in metrics:
        algorithm = str(metric.get("algorithm") or "").lower()
        if algorithm.startswith("run_"):
            algorithm = algorithm[4:]
        operator_resources[(str(metric.get("request_id") or ""), algorithm)] = str(
            metric.get("native_admission_resource")
            or metric.get("device")
            or "cpu"
        ).lower()
    samples = _resources(args.external_resources)
    if not intervals or not samples:
        raise SystemExit("timeline requires request intervals and resource samples")
    t0 = min(int(row["submit_timestamp_ns"]) for row in requests)
    t1 = max(int(row["end_timestamp_ns"]) for row in requests)
    ordered_requests = sorted(
        requests, key=lambda row: (int(row["client_slot_id"]), int(row["turn_id"]))
    )
    request_order = {row["request_id"]: index for index, row in enumerate(ordered_requests)}

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".intervals.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(intervals[0]))
        writer.writeheader()
        writer.writerows(intervals)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(15, 13),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 3.0, 1.25, 1.25]},
    )
    colors = {
        "request.total": "#dddddd",
        "llm": "#4c78a8",
        "cpu": "#f58518",
        "gpu": "#54a24b",
        "workflow": "#b279a2",
    }
    for row in ordered_requests:
        y = request_order[row["request_id"]]
        start = (int(row["submit_timestamp_ns"]) - t0) / 1e9
        duration = (int(row["end_timestamp_ns"]) - int(row["submit_timestamp_ns"])) / 1e9
        axes[0].broken_barh([(start, duration)], (y - 0.39, 0.78), color=colors["request.total"])
    for interval in intervals:
        if interval["stage"] == "request.total":
            continue
        y = request_order[interval["request_id"]]
        start = (interval["started_ns"] - t0) / 1e9
        duration = (interval["ended_ns"] - interval["started_ns"]) / 1e9
        if interval["stage"].startswith("llm."):
            color = colors["llm"]
        elif interval["stage"] == "compute.tool_call":
            algorithm = str(interval["algorithm"] or "").lower()
            if algorithm.startswith("run_"):
                algorithm = algorithm[4:]
            resource = operator_resources.get(
                (interval["request_id"], algorithm), "cpu"
            )
            color = colors["gpu"] if resource in {"gpu", "cuda"} else colors["cpu"]
        else:
            color = colors["workflow"]
        axes[0].broken_barh([(start, duration)], (y - 0.30, 0.60), color=color)
    axes[0].set_yticks(range(len(ordered_requests)))
    axes[0].set_yticklabels(
        [
            f"slot {row['client_slot_id']} {row['user_type']}{row['turn_id']}"
            for row in ordered_requests
        ],
        fontsize=8,
    )
    axes[0].invert_yaxis()
    axes[0].set_title("Request/stage lanes (actual event intervals)")
    axes[0].legend(
        handles=[
            Patch(color=colors["llm"], label="LLM"),
            Patch(color=colors["cpu"], label="CPU graph operator"),
            Patch(color=colors["gpu"], label="GPU graph operator"),
            Patch(color=colors["workflow"], label="workflow"),
        ],
        ncol=4,
        loc="upper right",
    )

    selected_samples = [sample for sample in samples if t0 <= sample["timestamp_ns"] <= t1]
    times = np.array([(sample["timestamp_ns"] - t0) / 1e9 for sample in selected_samples])
    cpu = np.array([sample["host"]["logical_cpu_percent"] for sample in selected_samples]).T
    if len(times) > 1:
        extent = [times[0], times[-1], cpu.shape[0] - 0.5, -0.5]
    else:
        extent = [0, max(1.0, (t1 - t0) / 1e9), cpu.shape[0] - 0.5, -0.5]
    image = axes[1].imshow(cpu, aspect="auto", extent=extent, vmin=0, vmax=100, cmap="viridis")
    axes[1].set_ylabel("Logical CPU")
    axes[1].set_title("Per-logical-CPU utilization samples (0.5 s target interval)")
    fig.colorbar(image, ax=axes[1], label="utilization %", pad=0.01)

    gpu_series: dict[int, list[float]] = {0: [], 1: []}
    for sample in selected_samples:
        by_index = {int(gpu["physical_index"]): gpu for gpu in sample.get("gpus") or []}
        for index in gpu_series:
            gpu_series[index].append(float(by_index.get(index, {}).get("utilization_gpu_percent") or 0.0))
    axes[2].plot(times, gpu_series[0], label="GPU 0 graph", color=colors["gpu"])
    axes[2].plot(times, gpu_series[1], label="GPU 1 Ollama", color=colors["llm"])
    axes[2].set_ylabel("GPU util %")
    axes[2].set_ylim(0, 105)
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.25)
    axes[2].set_title("Physical GPU utilization samples (not per-kernel traces)")

    active_cpu = np.zeros(len(times))
    active_gpu = np.zeros(len(times))
    queued_cpu = np.zeros(len(times))
    queued_gpu = np.zeros(len(times))
    for metric in metrics:
        started = int(metric["native_execution_started_ns"])
        ended = int(metric["native_execution_ended_ns"])
        wait_s = float(metric.get("native_admission_wait_s") or 0.0)
        ready = started - int(wait_s * 1e9)
        is_gpu = metric.get("native_admission_resource") == "gpu"
        active = active_gpu if is_gpu else active_cpu
        queued = queued_gpu if is_gpu else queued_cpu
        sample_ns = np.array([sample["timestamp_ns"] for sample in selected_samples])
        active[(sample_ns >= started) & (sample_ns < ended)] += 1
        queued[(sample_ns >= ready) & (sample_ns < started)] += 1
    axes[3].step(times, active_cpu, where="post", label="CPU active", color=colors["cpu"])
    axes[3].step(times, active_gpu, where="post", label="GPU active", color=colors["gpu"])
    axes[3].step(times, queued_cpu, where="post", label="CPU native queued", linestyle="--")
    axes[3].step(times, queued_gpu, where="post", label="GPU native queued", linestyle="--")
    axes[3].set_ylabel("tasks")
    axes[3].set_xlabel("Seconds since first validation request submission")
    axes[3].set_title("Native execution and admission queue reconstructed from explicit timestamps")
    axes[3].legend(ncol=4, loc="upper right")
    axes[3].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
