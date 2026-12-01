#!/usr/bin/env python3
"""Render a YiGraph request-stage Gantt chart with CPU/GPU utilization."""

from __future__ import annotations

import argparse
import csv
import html
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import read_stage_events


COLORS = {
    "Engine/setup": "#7f8c8d",
    "LLM queue": "#f4a261",
    "LLM inference": "#e76f51",
    "Graph serialization": "#8ecae6",
    "Graph initialization": "#219ebc",
    "MCP/tool call": "#90be6d",
    "MCP executor queue": "#43aa8b",
    "CSR conversion": "#577590",
    "Native admission": "#f9c74f",
    "C++ OpenMP kernel": "#277da1",
    "CUDA graph kernel": "#7b2cbf",
    "Backend Top-K": "#d00000",
    "C++ to Python": "#ff6d00",
    "JSON encode": "#6a4c93",
    "Client JSON parse": "#b5179e",
}


def _event_key(event: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(event.get(field, ""))
        for field in (
            "request_id",
            "stage",
            "step_id",
            "operation",
            "tool",
            "algorithm",
        )
    )


def _category(stage: str) -> str | None:
    if stage.startswith("experiment."):
        return "Engine/setup"
    if stage == "llm.queue":
        return "LLM queue"
    if stage.startswith("llm."):
        return "LLM inference"
    if stage == "graph.serialize":
        return "Graph serialization"
    if stage == "graph.initialize":
        return "Graph initialization"
    if stage == "compute.tool_call":
        return "MCP/tool call"
    return None


def build_segments(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    stacks: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    segments: list[dict[str, Any]] = []
    metrics: list[Mapping[str, Any]] = []
    for event in events:
        kind = event.get("event")
        if kind == "metric" and event.get("stage") == "compute.kernel_metrics":
            metrics.append(event)
            continue
        key = _event_key(event)
        if kind == "start":
            stacks[key].append(event)
            continue
        if kind not in {"end", "error"} or not stacks[key]:
            continue
        started = stacks[key].pop()
        stage = str(event.get("stage", ""))
        category = _category(stage)
        if category is None:
            continue
        start_ns = int(started["timestamp_ns"])
        end_ns = int(event["timestamp_ns"])
        if end_ns <= start_ns:
            continue
        segments.append(
            {
                "request_id": str(event.get("request_id", "unknown")),
                "workload": str(event.get("workload", "")),
                "step_id": str(event.get("step_id", "")),
                "algorithm": str(event.get("algorithm", "")),
                "stage": stage,
                "category": category,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_s": (end_ns - start_ns) / 1e9,
                "placement": "measured",
            }
        )

    # v12 native metrics carry server/native epoch timestamps. Durations that
    # do not have their own absolute timestamp are placed in their measured
    # execution order and explicitly marked reconstructed in the CSV.
    for event in metrics:
        anchor_ns = int(event["timestamp_ns"])
        request_id = str(event.get("request_id", "unknown"))
        algorithm = str(event.get("algorithm", ""))
        kernel_category = (
            "CUDA graph kernel"
            if event.get("execution_backend") == "native_cuda"
            else "C++ OpenMP kernel"
        )
        native_started_ns = int(event.get("native_execution_started_ns") or 0)
        server_started_ns = int(event.get("server_service_started_ns") or 0)
        server_ended_ns = int(event.get("server_service_ended_ns") or 0)
        queue_s = float(event.get("mcp_executor_queue_wait_s") or 0.0)
        admission_s = float(event.get("native_admission_wait_s") or 0.0)
        if queue_s > 0 and server_started_ns > 0:
            segments.append(
                {
                    "request_id": request_id,
                    "workload": str(event.get("workload", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": algorithm,
                    "stage": "compute.kernel_metrics",
                    "category": "MCP executor queue",
                    "start_ns": server_started_ns - int(queue_s * 1e9),
                    "end_ns": server_started_ns,
                    "duration_s": queue_s,
                    "placement": "measured_duration_anchored_to_server_start",
                }
            )
        if native_started_ns <= 0:
            native_started_ns = anchor_ns
        conversion_s = float(event.get("native_graph_conversion_wall_s") or 0.0)
        pre_native_end_ns = native_started_ns - int(admission_s * 1e9)
        for category, duration in (
            ("CSR conversion", conversion_s),
            ("Native admission", admission_s),
        ):
            if duration <= 0:
                continue
            end_ns = (
                pre_native_end_ns
                if category == "CSR conversion"
                else native_started_ns
            )
            start_ns = end_ns - int(duration * 1e9)
            segments.append(
                {
                    "request_id": request_id,
                    "workload": str(event.get("workload", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": algorithm,
                    "stage": "compute.kernel_metrics",
                    "category": category,
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_s": duration,
                    "placement": "measured_duration_anchored_to_native_start",
                }
            )
        cursor_ns = native_started_ns
        durations = (
            (kernel_category, float(event.get("native_kernel_wall_s") or 0.0)),
            ("Backend Top-K", float(event.get("native_topk_selection_wall_s") or 0.0)),
            ("C++ to Python", float(event.get("native_result_conversion_wall_s") or 0.0)),
        )
        for category, duration in durations:
            if duration <= 0:
                continue
            end_ns = cursor_ns + int(duration * 1e9)
            segments.append(
                {
                    "request_id": request_id,
                    "workload": str(event.get("workload", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": algorithm,
                    "stage": "compute.kernel_metrics",
                    "category": category,
                    "start_ns": cursor_ns,
                    "end_ns": end_ns,
                    "duration_s": duration,
                    "placement": "duration_reconstructed_from_native_start",
                }
            )
            cursor_ns = end_ns
        json_s = float(event.get("json_encode_wall_s") or 0.0)
        if json_s > 0 and server_ended_ns > 0:
            segments.append(
                {
                    "request_id": request_id,
                    "workload": str(event.get("workload", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": algorithm,
                    "stage": "compute.kernel_metrics",
                    "category": "JSON encode",
                    "start_ns": server_ended_ns,
                    "end_ns": server_ended_ns + int(json_s * 1e9),
                    "duration_s": json_s,
                    "placement": "measured_duration_anchored_to_pre_encode_end",
                }
            )
        parse_s = float(event.get("client_json_parse_wall_s") or 0.0)
        if parse_s > 0:
            segments.append(
                {
                    "request_id": request_id,
                    "workload": str(event.get("workload", "")),
                    "step_id": str(event.get("step_id", "")),
                    "algorithm": algorithm,
                    "stage": "compute.kernel_metrics",
                    "category": "Client JSON parse",
                    "start_ns": anchor_ns - int(parse_s * 1e9),
                    "end_ns": anchor_ns,
                    "duration_s": parse_s,
                    "placement": "measured_duration_anchored_to_client_metric",
                }
            )
    return segments


def _request_sort_key(request_id: str) -> tuple[int, int, int, str]:
    if request_id == "setup":
        return (0, 0, 0, request_id)
    matched = re.search(r"-(\d+)u-u(\d+)(?:-r(\d+))?$", request_id)
    if matched:
        request_index = int(matched.group(3) or 0)
        return (
            1,
            int(matched.group(1)),
            int(matched.group(2)) * 1000 + request_index,
            request_id,
        )
    return (2, 0, 0, request_id)


def _read_resources(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _write_segments(path: Path, segments: list[dict[str, Any]], zero_ns: int) -> None:
    fields = (
        "request_id",
        "workload",
        "step_id",
        "algorithm",
        "stage",
        "category",
        "start_s",
        "end_s",
        "duration_s",
        "placement",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for segment in sorted(segments, key=lambda item: item["start_ns"]):
            writer.writerow(
                {
                    **{field: segment.get(field, "") for field in fields},
                    "start_s": round((segment["start_ns"] - zero_ns) / 1e9, 6),
                    "end_s": round((segment["end_ns"] - zero_ns) / 1e9, 6),
                    "duration_s": round(float(segment["duration_s"]), 6),
                }
            )


def render(
    execution_log: Path,
    resources_path: Path,
    output_prefix: Path,
    title: str,
) -> dict[str, Any]:
    events = read_stage_events(execution_log)
    segments = build_segments(events)
    if not segments:
        raise ValueError("no plottable stage intervals found")
    resources = _read_resources(resources_path)
    zero_ns = min(
        [segment["start_ns"] for segment in segments]
        + [int(row["timestamp_ns"]) for row in resources]
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    _write_segments(output_prefix.with_name(output_prefix.name + "_segments.csv"), segments, zero_ns)

    request_ids = sorted(
        {segment["request_id"] for segment in segments}, key=_request_sort_key
    )
    row_for = {request_id: index for index, request_id in enumerate(request_ids)}
    elapsed_resources = [
        (int(row["timestamp_ns"]) - zero_ns) / 1e9 for row in resources
    ]
    maximum_s = max(
        max((segment["end_ns"] - zero_ns) / 1e9 for segment in segments),
        max(elapsed_resources, default=0.0),
        1.0,
    )

    width = 1800
    left = 285
    right = 55
    legend_top = 54
    timeline_top = 126
    lane_height = 46
    timeline_height = max(90, len(request_ids) * lane_height)
    resource_top = timeline_top + timeline_height + 65
    resource_height = 210
    gpu_top = resource_top + resource_height + 52
    gpu_height = 180
    bottom = 70
    height = gpu_top + gpu_height + bottom
    plot_width = width - left - right

    def x_position(seconds: float) -> float:
        return left + max(0.0, min(maximum_s, seconds)) / maximum_s * plot_width

    def lane_y(request_id: str) -> float:
        return timeline_top + row_for[request_id] * lane_height + lane_height / 2

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="28" y="31" font-family="sans-serif" font-size="20" font-weight="700">{html.escape(title)}</text>',
    ]

    legend_x = 30
    for label, color in COLORS.items():
        if legend_x > width - 220:
            legend_x = 30
            legend_top += 27
        svg.append(
            f'<rect x="{legend_x}" y="{legend_top}" width="15" height="15" rx="2" fill="{color}"/>'
            f'<text x="{legend_x + 21}" y="{legend_top + 12}" font-family="sans-serif" font-size="12">{html.escape(label)}</text>'
        )
        legend_x += max(145, len(label) * 7 + 42)

    tick_count = 10
    for tick in range(tick_count + 1):
        seconds = maximum_s * tick / tick_count
        x = x_position(seconds)
        svg.append(
            f'<line x1="{x:.2f}" y1="{timeline_top}" x2="{x:.2f}" y2="{gpu_top + gpu_height}" stroke="#e1e5e8" stroke-width="1"/>'
            f'<text x="{x:.2f}" y="{gpu_top + gpu_height + 27}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#495057">{seconds:.0f}</text>'
        )

    for request_id in request_ids:
        y = lane_y(request_id)
        svg.append(
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" font-family="monospace" font-size="12">{html.escape(request_id)}</text>'
            f'<line x1="{left}" y1="{y + lane_height / 2:.2f}" x2="{width - right}" y2="{y + lane_height / 2:.2f}" stroke="#f0f1f2"/>'
        )

    native_categories = {
        "MCP executor queue",
        "CSR conversion",
        "Native admission",
        "C++ OpenMP kernel",
        "CUDA graph kernel",
        "Backend Top-K",
        "C++ to Python",
        "JSON encode",
        "Client JSON parse",
    }
    for segment in segments:
        start_s = (segment["start_ns"] - zero_ns) / 1e9
        end_s = (segment["end_ns"] - zero_ns) / 1e9
        x = x_position(start_s)
        bar_width = max(1.2, x_position(end_s) - x)
        native_detail = segment["category"] in native_categories
        bar_height = 15 if native_detail else 31
        y = lane_y(segment["request_id"]) - bar_height / 2
        stroke = "#1d3557" if native_detail else "#ffffff"
        svg.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height}" rx="2" fill="{COLORS[segment["category"]]}" fill-opacity="{1.0 if native_detail else 0.78}" stroke="{stroke}" stroke-width="0.7">'
            f'<title>{html.escape(segment["category"])} | {html.escape(segment["algorithm"])} | {segment["duration_s"]:.6f}s</title></rect>'
        )

    svg.append(
        f'<text x="24" y="{resource_top - 14}" font-family="sans-serif" font-size="14" font-weight="700">CPU utilization</text>'
        f'<rect x="{left}" y="{resource_top}" width="{plot_width}" height="{resource_height}" fill="#fbfcfd" stroke="#ced4da"/>'
    )
    resource_series: list[tuple[str, str, list[float]]] = []
    cpu_max = 1.0
    if resources:
        logical_cpus = psutil_cpu_count()
        host_cpu = [float(row["host_cpu_percent"]) * logical_cpus / 100.0 for row in resources]
        # Older samples can contain a one-interval spike when an already-busy
        # child process is first discovered.  No process group can consume more
        # cores than the host, so cap visualization-only values at capacity.
        yigraph_cpu = [
            min(logical_cpus, float(row["yigraph_cpu_cores"])) for row in resources
        ]
        ollama_cpu = [
            min(logical_cpus, float(row["ollama_cpu_cores"])) for row in resources
        ]
        resource_series = [
            ("Host CPU", "#adb5bd", host_cpu),
            ("YiGraph + MCP", "#277da1", yigraph_cpu),
            ("Ollama", "#e76f51", ollama_cpu),
        ]
        cpu_max = max(1.0, *(max(values, default=0.0) for _, _, values in resource_series))
        cpu_max = math.ceil(cpu_max / 5.0) * 5.0

    def resource_y(cores: float) -> float:
        return resource_top + resource_height - cores / cpu_max * resource_height

    for tick in range(5):
        cores = cpu_max * tick / 4
        y = resource_y(cores)
        svg.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" stroke="#e9ecef"/>'
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{cores:.0f}</text>'
        )
    resource_legend_x = left + 12
    for label, color, values in resource_series:
        points = " ".join(
            f"{x_position(seconds):.2f},{resource_y(value):.2f}"
            for seconds, value in zip(elapsed_resources, values)
        )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<line x1="{resource_legend_x}" y1="{resource_top + 17}" x2="{resource_legend_x + 22}" y2="{resource_top + 17}" stroke="{color}" stroke-width="3"/>'
            f'<text x="{resource_legend_x + 28}" y="{resource_top + 21}" font-family="sans-serif" font-size="11">{html.escape(label)}</text>'
        )
        resource_legend_x += 150

    svg.append(
        f'<text x="24" y="{gpu_top - 14}" font-family="sans-serif" font-size="14" font-weight="700">GPU SM utilization by role (%)</text>'
        f'<rect x="{left}" y="{gpu_top}" width="{plot_width}" height="{gpu_height}" fill="#fbfcfd" stroke="#ced4da"/>'
    )
    gpu_series: list[tuple[str, str, list[float]]] = []
    if resources:
        def resource_values(field: str) -> list[float]:
            values = []
            for row in resources:
                try:
                    values.append(float(row.get(field) or 0.0))
                except (TypeError, ValueError):
                    values.append(0.0)
            return values

        gpu_series = [
            ("Device average", "#adb5bd", resource_values("gpu_device_util_percent")),
            ("YiGraph graph GPU", "#7b2cbf", resource_values("yigraph_gpu_sm_percent")),
            ("Ollama inference GPU", "#e76f51", resource_values("ollama_gpu_sm_percent")),
        ]

    def gpu_y(percent: float) -> float:
        bounded = max(0.0, min(100.0, percent))
        return gpu_top + gpu_height - bounded / 100.0 * gpu_height

    for tick in range(5):
        percent = 100.0 * tick / 4
        y = gpu_y(percent)
        svg.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" stroke="#e9ecef"/>'
            f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{percent:.0f}</text>'
        )
    gpu_legend_x = left + 12
    for label, color, values in gpu_series:
        points = " ".join(
            f"{x_position(seconds):.2f},{gpu_y(value):.2f}"
            for seconds, value in zip(elapsed_resources, values)
        )
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<line x1="{gpu_legend_x}" y1="{gpu_top + 17}" x2="{gpu_legend_x + 22}" y2="{gpu_top + 17}" stroke="{color}" stroke-width="3"/>'
            f'<text x="{gpu_legend_x + 28}" y="{gpu_top + 21}" font-family="sans-serif" font-size="11">{html.escape(label)}</text>'
        )
        gpu_legend_x += 190
    svg.append(
        f'<text x="{left + plot_width / 2:.2f}" y="{height - 18}" text-anchor="middle" font-family="sans-serif" font-size="13">Seconds from experiment start</text>'
        '</svg>'
    )
    output_prefix.with_suffix(".svg").write_text("\n".join(svg), encoding="utf-8")

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
        title_font = font
    draw.text((28, 10), title, fill="#111111", font=title_font)
    png_legend_x = 30
    png_legend_y = 54
    for label, color in COLORS.items():
        label_width = draw.textlength(label, font=font)
        item_width = max(145, label_width + 44)
        if png_legend_x + item_width > width - 30:
            png_legend_x = 30
            png_legend_y += 26
        draw.rounded_rectangle(
            (png_legend_x, png_legend_y, png_legend_x + 15, png_legend_y + 15),
            radius=2,
            fill=color,
        )
        draw.text(
            (png_legend_x + 21, png_legend_y),
            label,
            fill="#212529",
            font=font,
        )
        png_legend_x += item_width
    for tick in range(tick_count + 1):
        seconds = maximum_s * tick / tick_count
        x = x_position(seconds)
        draw.line((x, timeline_top, x, gpu_top + gpu_height), fill="#e1e5e8")
        draw.text((x - 10, gpu_top + gpu_height + 8), f"{seconds:.0f}", fill="#495057", font=font)
    for request_id in request_ids:
        y = lane_y(request_id)
        label_width = draw.textlength(request_id, font=font)
        draw.text((left - label_width - 12, y - 7), request_id, fill="#111111", font=font)
    for segment in segments:
        start_s = (segment["start_ns"] - zero_ns) / 1e9
        end_s = (segment["end_ns"] - zero_ns) / 1e9
        x0 = x_position(start_s)
        x1 = max(x0 + 1.2, x_position(end_s))
        native_detail = segment["category"] in native_categories
        bar_height = 15 if native_detail else 31
        y = lane_y(segment["request_id"])
        draw.rounded_rectangle(
            (x0, y - bar_height / 2, x1, y + bar_height / 2),
            radius=2,
            fill=COLORS[segment["category"]],
            outline="#1d3557" if native_detail else None,
        )
    draw.text((24, resource_top - 22), "CPU utilization (cores)", fill="#111111", font=font)
    draw.rectangle((left, resource_top, width - right, resource_top + resource_height), outline="#ced4da", fill="#fbfcfd")
    for tick in range(5):
        cores = cpu_max * tick / 4
        y = resource_y(cores)
        draw.line((left, y, width - right, y), fill="#e9ecef")
        draw.text((left - 42, y - 7), f"{cores:.0f}", fill="#495057", font=font)
    for label, color, values in resource_series:
        points = [
            (x_position(seconds), resource_y(value))
            for seconds, value in zip(elapsed_resources, values)
        ]
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
    draw.text((24, gpu_top - 22), "GPU SM utilization by role (%)", fill="#111111", font=font)
    draw.rectangle((left, gpu_top, width - right, gpu_top + gpu_height), outline="#ced4da", fill="#fbfcfd")
    for tick in range(5):
        percent = 100.0 * tick / 4
        y = gpu_y(percent)
        draw.line((left, y, width - right, y), fill="#e9ecef")
        draw.text((left - 42, y - 7), f"{percent:.0f}", fill="#495057", font=font)
    for label, color, values in gpu_series:
        points = [
            (x_position(seconds), gpu_y(value))
            for seconds, value in zip(elapsed_resources, values)
        ]
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
    image.save(output_prefix.with_suffix(".png"))
    return {
        "events": len(events),
        "segments": len(segments),
        "request_lanes": len(request_ids),
        "resource_samples": len(resources),
    }


def psutil_cpu_count() -> int:
    try:
        import psutil

        return psutil.cpu_count(logical=True) or 1
    except ImportError:
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-log", type=Path, required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="YiGraph natural-language to native C++ execution timeline",
    )
    args = parser.parse_args()
    result = render(args.execution_log, args.resources, args.output_prefix, args.title)
    print(result)


if __name__ == "__main__":
    main()
