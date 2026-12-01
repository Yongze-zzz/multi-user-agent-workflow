#!/usr/bin/env python3
"""Aggregate continuous multi-user repeats and draw the paper motivation figure."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else math.nan


def _stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    analysis = root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    summary_paths = sorted((root / "runs").glob("**/run_summary.json"))
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in summary_paths]
    if not summaries:
        raise SystemExit(f"no formal run summaries under {root / 'runs'}")

    run_rows = []
    for path, summary in zip(summary_paths, summaries):
        run_rows.append(
            {
                "run_id": summary["run_id"],
                "N": int(summary["N"]),
                "measurement_seconds": float(summary["measurement_seconds"]),
                "throughput_req_s": float(summary["throughput_req_s"]),
                "throughput_req_min": float(summary["throughput_req_min"]),
                "latency_mean_s": summary["latency_mean_s"],
                "latency_p95_s": summary["latency_p95_s"],
                "throughput_successful_completions": summary[
                    "throughput_successful_completions"
                ],
                "latency_submitted_population": summary[
                    "latency_submitted_population"
                ],
                "latency_successful_population": summary[
                    "latency_successful_population"
                ],
                "latency_failed_population": summary["latency_failed_population"],
                "latency_success_rate": summary["latency_success_rate"],
                "plan_drift_count": summary["plan_drift_count"],
                "source": str(path.parent),
            }
        )
    with (analysis / "run_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[int(row["N"])].append(row)
    aggregate_rows = []
    for users in sorted(grouped):
        rows = grouped[users]
        throughput_s = [float(row["throughput_req_s"]) for row in rows]
        throughput_m = [float(row["throughput_req_min"]) for row in rows]
        latencies = [
            float(row["latency_mean_s"])
            for row in rows
            if row["latency_mean_s"] is not None
        ]
        aggregate_rows.append(
            {
                "N": users,
                "repeats": len(rows),
                "measurement_seconds": _mean(
                    [float(row["measurement_seconds"]) for row in rows]
                ),
                "throughput_req_s_mean": _mean(throughput_s),
                "throughput_req_s_stdev": _stdev(throughput_s),
                "throughput_req_min_mean": _mean(throughput_m),
                "throughput_req_min_stdev": _stdev(throughput_m),
                "latency_mean_s_mean": _mean(latencies),
                "latency_mean_s_stdev": _stdev(latencies),
                "successful_completions_total": sum(
                    int(row["throughput_successful_completions"]) for row in rows
                ),
                "latency_population_total": sum(
                    int(row["latency_submitted_population"]) for row in rows
                ),
                "latency_success_total": sum(
                    int(row["latency_successful_population"]) for row in rows
                ),
                "latency_failed_total": sum(
                    int(row["latency_failed_population"]) for row in rows
                ),
                "plan_drift_total": sum(int(row["plan_drift_count"]) for row in rows),
            }
        )
    with (analysis / "scalability_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    request_paths = sorted((root / "runs").glob("**/requests.csv"))
    request_rows = []
    request_fields: list[str] = []
    for path in request_paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["source_run_dir"] = str(path.parent)
            request_rows.append(row)
            for key in row:
                if key not in request_fields:
                    request_fields.append(key)
    if request_rows:
        with (analysis / "formal_requests.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=request_fields)
            writer.writeheader()
            writer.writerows(request_rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    users = [int(row["N"]) for row in aggregate_rows]
    throughput = [float(row["throughput_req_min_mean"]) for row in aggregate_rows]
    throughput_error = [
        float(row["throughput_req_min_stdev"]) for row in aggregate_rows
    ]
    latency = [float(row["latency_mean_s_mean"]) for row in aggregate_rows]
    latency_error = [float(row["latency_mean_s_stdev"]) for row in aggregate_rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].errorbar(users, throughput, yerr=throughput_error, marker="o", capsize=4)
    axes[0].set_xlabel("Concurrent active users N")
    axes[0].set_ylabel("Completed analysis requests / min")
    axes[0].set_title("(a) Sustained throughput")
    axes[1].errorbar(users, latency, yerr=latency_error, marker="o", capsize=4)
    axes[1].set_xlabel("Concurrent active users N")
    axes[1].set_ylabel("Mean end-to-end latency (s)")
    axes[1].set_title("(b) Request latency")
    for axis in axes:
        axis.set_xticks(users)
        axis.grid(True, alpha=0.25)
    repeats = sorted({int(row["repeats"]) for row in aggregate_rows})
    fig.suptitle(
        "YiGraph closed-loop multi-user scalability (error bars: run-to-run SD; "
        f"repeats={repeats})",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(analysis / "multi_user_scalability.png", dpi=220, bbox_inches="tight")
    fig.savefig(analysis / "multi_user_scalability.pdf", bbox_inches="tight")
    plt.close(fig)

    report = [
        "# Continuous multi-user scalability\n",
        (
            "All points use one frozen hardware/model/executor configuration, the same "
            "16-session/48-turn pool, closed-loop submission, and one common measurement "
            "window. Error bars are the standard deviation across independent runs.\n"
        ),
        "| N | repeats | req/min mean ± SD | latency mean ± SD (s) | success/latency sample | plan drift |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        report.append(
            f"| {row['N']} | {row['repeats']} | "
            f"{row['throughput_req_min_mean']:.3f} ± {row['throughput_req_min_stdev']:.3f} | "
            f"{row['latency_mean_s_mean']:.3f} ± {row['latency_mean_s_stdev']:.3f} | "
            f"{row['latency_success_total']}/{row['latency_population_total']} | "
            f"{row['plan_drift_total']} |"
        )
    (analysis / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (analysis / "analysis.json").write_text(
        json.dumps(
            {"runs": run_rows, "by_concurrency": aggregate_rows},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

