#!/usr/bin/env python3
"""Render a dependency-free SVG timeline for a sustained multi-user run.

The request/operator bars use explicit YiGraph stage timestamps.  CPU and GPU
panels use sampled host telemetry and intentionally do not claim per-user CPU
attribution when users share an MCP process and OpenMP runtime.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from scripts.plot_continuous_resource_timeline import _pair_intervals, _resources
from scripts.summarize_stage_traces import read_stage_events


COLORS = {
    "request": "#e5e7eb",
    "llm": "#4c78a8",
    "cpu": "#f58518",
    "gpu": "#54a24b",
    "workflow": "#b279a2",
    "grid": "#d1d5db",
    "text": "#111827",
    "muted": "#6b7280",
}


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _normalize_algorithm(value: Any) -> str:
    algorithm = str(value or "").lower()
    return algorithm[4:] if algorithm.startswith("run_") else algorithm


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def _heat_color(value: float) -> str:
    """Small blue-to-yellow perceptual-ish ramp without plotting dependencies."""
    value = max(0.0, min(100.0, value)) / 100.0
    stops = (
        (0.00, (31, 41, 72)),
        (0.25, (43, 86, 141)),
        (0.50, (33, 145, 140)),
        (0.75, (125, 193, 90)),
        (1.00, (253, 231, 37)),
    )
    for (left, c0), (right, c1) in zip(stops, stops[1:]):
        if value <= right:
            ratio = (value - left) / (right - left)
            rgb = tuple(round(a + ratio * (b - a)) for a, b in zip(c0, c1))
            return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
    return "rgb(253,231,37)"


def _downsample(samples: list[dict[str, Any]], maximum: int = 420) -> list[list[dict[str, Any]]]:
    if not samples:
        return []
    chunk = max(1, math.ceil(len(samples) / maximum))
    return [samples[index : index + chunk] for index in range(0, len(samples), chunk)]


def _polyline(points: Iterable[tuple[float, float]], color: str, width: float = 2.0) -> str:
    rendered = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{rendered}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--external-resources", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    with (args.run_dir / "requests.csv").open(newline="", encoding="utf-8") as handle:
        all_requests = list(csv.DictReader(handle))
    requests = [row for row in all_requests if _truthy(row.get("submit_in_measurement"))]
    if not requests:
        raise SystemExit("timeline requires requests submitted in the measurement window")
    request_ids = {row["request_id"] for row in requests}
    request_by_id = {row["request_id"]: row for row in requests}
    slots = sorted({int(row["client_slot_id"]) for row in requests})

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
    operator_resources: dict[tuple[str, str], str] = {}
    for metric in metrics:
        operator_resources[
            (str(metric.get("request_id") or ""), _normalize_algorithm(metric.get("algorithm")))
        ] = str(
            metric.get("native_admission_resource") or metric.get("device") or "cpu"
        ).lower()

    samples = _resources(args.external_resources)
    t0 = min(int(row["submit_timestamp_ns"]) for row in requests)
    t1 = max(int(row["end_timestamp_ns"]) for row in requests)
    samples = [sample for sample in samples if t0 <= sample["timestamp_ns"] <= t1]
    if not intervals or not samples:
        raise SystemExit("timeline requires paired stage intervals and resource samples")

    width = 1680
    left = 105
    right = 45
    plot_width = width - left - right
    header_height = 82
    lane_row_height = 38
    lane_height = 64 + lane_row_height * len(slots)
    cpu_height = 470
    gpu_height = 185
    queue_height = 185
    gap = 34
    footer_height = 72
    height = header_height + lane_height + cpu_height + gpu_height + queue_height + gap * 3 + footer_height
    duration_s = max(1e-9, (t1 - t0) / 1e9)

    def x_from_ns(timestamp_ns: int) -> float:
        return left + (timestamp_ns - t0) / 1e9 / duration_s * plot_width

    svg: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:DejaVu Sans,Arial,sans-serif;fill:#111827}</style>',
        f'<text x="{left}" y="31" font-size="23" font-weight="700">{_escape(args.run_dir.name)} resource timeline</text>',
        (
            f'<text x="{left}" y="55" font-size="13" fill="{COLORS["muted"]}">'
            f'{len(slots)} active user slots · {len(requests)} measurement-submitted requests · '
            f'{duration_s:.1f} s tracked span</text>'
        ),
    ]

    tick_count = 8
    tick_seconds = [duration_s * index / tick_count for index in range(tick_count + 1)]

    def panel(y: float, panel_height: float, title: str) -> None:
        svg.append(
            f'<rect x="{left}" y="{y}" width="{plot_width}" height="{panel_height}" '
            'fill="#fafafa" stroke="#d1d5db"/>'
        )
        svg.append(f'<text x="{left}" y="{y - 9}" font-size="15" font-weight="700">{_escape(title)}</text>')
        for second in tick_seconds:
            x = left + second / duration_s * plot_width
            svg.append(
                f'<line x1="{x:.2f}" y1="{y}" x2="{x:.2f}" y2="{y + panel_height}" '
                'stroke="#e5e7eb" stroke-width="1"/>'
            )

    lane_y = header_height + 28
    panel(lane_y, lane_height, "User/request stages (actual event timestamps)")
    slot_index = {slot: index for index, slot in enumerate(slots)}
    for slot in slots:
        y = lane_y + 30 + slot_index[slot] * lane_row_height
        svg.append(f'<text x="{left - 10}" y="{y + 16}" text-anchor="end" font-size="12">slot {slot}</text>')
        svg.append(
            f'<line x1="{left}" y1="{y + 29}" x2="{left + plot_width}" y2="{y + 29}" '
            'stroke="#e5e7eb"/>'
        )
    for request in requests:
        slot = int(request["client_slot_id"])
        y = lane_y + 30 + slot_index[slot] * lane_row_height
        start = x_from_ns(int(request["submit_timestamp_ns"]))
        end = x_from_ns(int(request["end_timestamp_ns"]))
        svg.append(
            f'<rect x="{start:.2f}" y="{y + 2}" width="{max(0.7, end - start):.2f}" height="27" '
            f'fill="{COLORS["request"]}" rx="2"><title>{_escape(request["request_id"])} '
            f'{float(request["latency_s"]):.3f} s</title></rect>'
        )
    for interval in intervals:
        request = request_by_id.get(interval["request_id"])
        if request is None or interval["stage"] == "request.total":
            continue
        slot = int(request["client_slot_id"])
        y = lane_y + 30 + slot_index[slot] * lane_row_height
        stage = str(interval["stage"])
        if stage.startswith("llm."):
            color, offset, bar_height = COLORS["llm"], 5, 8
        elif stage == "compute.tool_call":
            resource = operator_resources.get(
                (interval["request_id"], _normalize_algorithm(interval.get("algorithm"))), "cpu"
            )
            color = COLORS["gpu"] if resource in {"gpu", "cuda"} else COLORS["cpu"]
            offset, bar_height = 18, 8
        else:
            color, offset, bar_height = COLORS["workflow"], 14, 3
        start = x_from_ns(int(interval["started_ns"]))
        end = x_from_ns(int(interval["ended_ns"]))
        svg.append(
            f'<rect x="{start:.2f}" y="{y + offset}" width="{max(0.6, end - start):.2f}" '
            f'height="{bar_height}" fill="{color}" rx="1"><title>{_escape(interval["request_id"])} · '
            f'{_escape(stage)} · {_escape(interval.get("algorithm") or "")}</title></rect>'
        )
    legend_y = lane_y + lane_height - 13
    legend = (("request", "request"), ("llm", "LLM"), ("cpu", "CPU operator"), ("gpu", "GPU operator"), ("workflow", "workflow"))
    legend_x = left + 8
    for color_key, label in legend:
        svg.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="13" height="9" fill="{COLORS[color_key]}"/>')
        svg.append(f'<text x="{legend_x + 18}" y="{legend_y - 1}" font-size="11">{label}</text>')
        legend_x += 115

    cpu_y = lane_y + lane_height + gap
    panel(cpu_y, cpu_height, "Per-logical-CPU utilization (0.5 s target sampling; shared, not per-user attribution)")
    grouped = _downsample(samples)
    logical_count = len(samples[0]["host"]["logical_cpu_percent"])
    heat_top = cpu_y + 22
    heat_bottom = cpu_y + cpu_height - 24
    core_height = (heat_bottom - heat_top) / logical_count
    for group_index, group in enumerate(grouped):
        start_ns = int(group[0]["timestamp_ns"])
        end_ns = int(group[-1]["timestamp_ns"])
        if group_index + 1 < len(grouped):
            end_ns = int(grouped[group_index + 1][0]["timestamp_ns"])
        x0 = x_from_ns(start_ns)
        x1 = x_from_ns(end_ns)
        for core in range(logical_count):
            utilization = mean(float(sample["host"]["logical_cpu_percent"][core]) for sample in group)
            y = heat_top + core * core_height
            svg.append(
                f'<rect x="{x0:.2f}" y="{y:.2f}" width="{max(0.8, x1 - x0 + 0.2):.2f}" '
                f'height="{core_height + 0.2:.2f}" fill="{_heat_color(utilization)}"/>'
            )
    for core in range(0, logical_count, 5):
        y = heat_top + (core + 0.7) * core_height
        svg.append(f'<text x="{left - 9}" y="{y:.2f}" text-anchor="end" font-size="10">CPU {core}</text>')
    scale_x = left + plot_width - 205
    for index in range(11):
        svg.append(
            f'<rect x="{scale_x + index * 15}" y="{cpu_y + 4}" width="15" height="8" '
            f'fill="{_heat_color(index * 10)}"/>'
        )
    svg.append(f'<text x="{scale_x - 6}" y="{cpu_y + 12}" text-anchor="end" font-size="10">0%</text>')
    svg.append(f'<text x="{scale_x + 171}" y="{cpu_y + 12}" font-size="10">100%</text>')

    gpu_y = cpu_y + cpu_height + gap
    panel(gpu_y, gpu_height, "Physical GPU utilization samples")
    gpu_top, gpu_bottom = gpu_y + 20, gpu_y + gpu_height - 26
    for percent in (0, 25, 50, 75, 100):
        y = gpu_bottom - percent / 100 * (gpu_bottom - gpu_top)
        svg.append(f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" stroke="#e5e7eb"/>')
        svg.append(f'<text x="{left - 9}" y="{y + 4:.2f}" text-anchor="end" font-size="10">{percent}%</text>')
    gpu_values: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    for sample in samples:
        by_index = {int(gpu["physical_index"]): gpu for gpu in sample.get("gpus") or []}
        for index in gpu_values:
            utilization = float(by_index.get(index, {}).get("utilization_gpu_percent") or 0.0)
            x = x_from_ns(int(sample["timestamp_ns"]))
            y = gpu_bottom - utilization / 100 * (gpu_bottom - gpu_top)
            gpu_values[index].append((x, y))
    svg.append(_polyline(gpu_values[0], COLORS["gpu"]))
    svg.append(_polyline(gpu_values[1], COLORS["llm"]))
    svg.append(f'<text x="{left + 10}" y="{gpu_y + 16}" font-size="11" fill="{COLORS["gpu"]}">GPU 0 graph</text>')
    svg.append(f'<text x="{left + 105}" y="{gpu_y + 16}" font-size="11" fill="{COLORS["llm"]}">GPU 1 Ollama</text>')

    queue_y = gpu_y + gpu_height + gap
    panel(queue_y, queue_height, "Native executor activity reconstructed from explicit operator timestamps")
    sample_ns = [int(sample["timestamp_ns"]) for sample in samples]
    active_cpu = [0] * len(samples)
    active_gpu = [0] * len(samples)
    queued_cpu = [0] * len(samples)
    queued_gpu = [0] * len(samples)
    for metric in metrics:
        started = int(metric["native_execution_started_ns"])
        ended = int(metric["native_execution_ended_ns"])
        ready = started - int(float(metric.get("native_admission_wait_s") or 0.0) * 1e9)
        is_gpu = str(metric.get("native_admission_resource") or "cpu").lower() in {"gpu", "cuda"}
        active = active_gpu if is_gpu else active_cpu
        queued = queued_gpu if is_gpu else queued_cpu
        for index, timestamp in enumerate(sample_ns):
            if started <= timestamp < ended:
                active[index] += 1
            if ready <= timestamp < started:
                queued[index] += 1
    maximum_tasks = max(1, *(active_cpu + active_gpu + queued_cpu + queued_gpu))
    queue_top, queue_bottom = queue_y + 22, queue_y + queue_height - 26
    queue_series = (
        (active_cpu, COLORS["cpu"], "CPU active", ""),
        (active_gpu, COLORS["gpu"], "GPU active", ""),
        (queued_cpu, "#9a3412", "CPU queued", "5,4"),
        (queued_gpu, "#166534", "GPU queued", "5,4"),
    )
    for values, color, _label, dash in queue_series:
        points = []
        for sample, value in zip(samples, values):
            x = x_from_ns(int(sample["timestamp_ns"]))
            y = queue_bottom - value / maximum_tasks * (queue_bottom - queue_top)
            points.append((x, y))
        line = _polyline(points, color, 1.8)
        if dash:
            line = line.replace("/>", f' stroke-dasharray="{dash}"/>')
        svg.append(line)
    for value in range(maximum_tasks + 1):
        y = queue_bottom - value / maximum_tasks * (queue_bottom - queue_top)
        svg.append(f'<text x="{left - 9}" y="{y + 4:.2f}" text-anchor="end" font-size="10">{value}</text>')
    legend_x = left + 10
    for _values, color, label, dash in queue_series:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{legend_x}" y1="{queue_y + 13}" x2="{legend_x + 25}" y2="{queue_y + 13}" stroke="{color}" stroke-width="2"{dash_attr}/>')
        svg.append(f'<text x="{legend_x + 31}" y="{queue_y + 17}" font-size="11">{label}</text>')
        legend_x += 145

    for second in tick_seconds:
        x = left + second / duration_s * plot_width
        svg.append(f'<text x="{x:.2f}" y="{queue_y + queue_height + 20}" text-anchor="middle" font-size="11">{second:.0f}</text>')
    svg.append(f'<text x="{left + plot_width / 2}" y="{queue_y + queue_height + 42}" text-anchor="middle" font-size="12">seconds since first measurement request submission</text>')
    svg.append(
        f'<text x="{left}" y="{height - 22}" font-size="11" fill="{COLORS["muted"]}">'
        'Method: request/operator bars are explicit event intervals; CPU/GPU panels are sampled utilization. '
        'Shared OpenMP CPU samples are not exact per-user CPU accounting.</text>'
    )
    svg.append("</svg>")

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    svg_path = args.output_prefix.with_suffix(".svg")
    svg_path.write_text("\n".join(svg) + "\n", encoding="utf-8")

    interval_rows = []
    for interval in intervals:
        request = request_by_id.get(interval["request_id"])
        if request is None:
            continue
        interval_rows.append(
            {
                **interval,
                "client_slot_id": request["client_slot_id"],
                "user_type": request["user_type"],
                "turn_id": request["turn_id"],
                "duration_s": (int(interval["ended_ns"]) - int(interval["started_ns"])) / 1e9,
            }
        )
    csv_path = args.output_prefix.with_suffix(".intervals.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(interval_rows[0]))
        writer.writeheader()
        writer.writerows(interval_rows)

    gpu1 = []
    host_cpu = []
    for sample in samples:
        host_cpu.append(float(sample["host"]["cpu_percent"]))
        by_index = {int(gpu["physical_index"]): gpu for gpu in sample.get("gpus") or []}
        gpu1.append(float(by_index.get(1, {}).get("utilization_gpu_percent") or 0.0))
    summary = {
        "run_dir": str(args.run_dir),
        "measurement_request_count": len(requests),
        "client_slots": slots,
        "tracked_span_s": duration_s,
        "resource_samples": len(samples),
        "stage_intervals": len(interval_rows),
        "host_cpu_mean_percent": mean(host_cpu),
        "host_cpu_p95_percent": _percentile(host_cpu, 0.95),
        "gpu1_mean_percent": mean(gpu1),
        "gpu1_p95_percent": _percentile(gpu1, 0.95),
        "attribution_note": (
            "Request/operator intervals are request-correlated; logical CPU utilization is "
            "shared sampled telemetry and is not exact per-user CPU accounting."
        ),
    }
    args.output_prefix.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"svg": str(svg_path), "intervals": str(csv_path), **summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
