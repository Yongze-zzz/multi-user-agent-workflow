#!/usr/bin/env python3
"""Combine v12 A/B/C/D run artifacts into one causal-comparison report."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


REQUEST_RE = re.compile(r"native-nl-(\d+)u-rep(\d+)-")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def integer(value: Any, default: int = -1) -> int:
    parsed = number(value)
    return default if parsed is None else int(parsed)


def request_scope(request_id: Any) -> dict[str, int]:
    matched = REQUEST_RE.search(str(request_id or ""))
    if not matched:
        return {}
    return {"case_users": int(matched.group(1)), "repetition": int(matched.group(2))}


def measurement_class(request_id: Any) -> str:
    value = str(request_id or "")
    if REQUEST_RE.search(value):
        return "formal"
    if "warmup" in value:
        return "warmup"
    return "diagnostic_or_setup"


def summarize_operators(operator_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in operator_rows:
        users = row.get("case_users")
        if users is None:
            continue
        grouped[
            (
                str(row.get("case_label")),
                int(users),
                str(row.get("algorithm")),
            )
        ].append(row)
    metrics = (
        "mcp_executor_queue_wait_s",
        "native_admission_wait_s",
        "native_kernel_wall_s",
        "native_service_wall_s",
        "native_score_finalize_wall_s",
        "native_topk_selection_wall_s",
        "native_result_conversion_wall_s",
        "result_python_serialize_wall_s",
        "json_encode_wall_s",
        "client_json_parse_wall_s",
        "mcp_round_trip_s",
        "task_wall_s",
        "gpu_kernel_ms",
        "gpu_result_d2h_ms",
        "gpu_result_d2h_bytes",
        "mcp_response_bytes",
    )
    result: list[dict[str, Any]] = []
    for (label, users, algorithm), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "case_label": label,
            "case_users": users,
            "algorithm": algorithm,
            "calls": len(rows),
            "native_threads": sorted(
                {
                    int(value)
                    for row in rows
                    if (value := number(row.get("native_threads"))) is not None
                }
            ),
            "result_modes": sorted(
                {
                    str(row.get("native_result_mode_effective"))
                    for row in rows
                    if row.get("native_result_mode_effective")
                }
            ),
        }
        for metric in metrics:
            values = [
                value
                for row in rows
                if (value := number(row.get(metric))) is not None
            ]
            if not values:
                continue
            summary[f"{metric}_mean"] = mean(values)
            summary[f"{metric}_std"] = pstdev(values) if len(values) > 1 else None
            summary[f"{metric}_min"] = min(values)
            summary[f"{metric}_max"] = max(values)
        result.append(summary)
    return result


def factorial_contrasts(
    aggregate_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_case = {
        (str(row["case_label"]), int(row["case_users"])): row
        for row in aggregate_rows
    }
    comparisons = (
        ("topk_at_cpu_s", "A_full_cpu_s", "B_topk_cpu_s"),
        ("topk_at_cpu_p", "C_full_cpu_p", "D_topk_cpu_p"),
        ("cpu_p_at_full", "A_full_cpu_s", "C_full_cpu_p"),
        ("cpu_p_at_topk", "B_topk_cpu_s", "D_topk_cpu_p"),
    )
    metrics = (
        "makespan_s",
        "throughput_requests_per_s",
        "latency_mean_s",
        "llm_queue_s_sum",
        "mcp_executor_queue_wait_s_sum",
        "native_admission_wait_s_sum",
        "native_kernel_wall_s_sum",
        "native_service_wall_s_sum",
        "gpu_task_wall_s_sum",
        "gpu_result_d2h_bytes_sum",
        "topk_selection_s_sum",
        "cpp_to_python_s_sum",
        "python_serialize_s_sum",
        "json_encode_s_sum",
        "client_parse_s_sum",
        "mcp_response_bytes_sum",
        "mcp_round_trip_s_sum",
        "python_postprocess_s_sum",
    )
    users = sorted({case_users for _label, case_users in by_case})
    rows: list[dict[str, Any]] = []
    for case_users in users:
        for name, baseline_label, variant_label in comparisons:
            baseline = by_case.get((baseline_label, case_users))
            variant = by_case.get((variant_label, case_users))
            if baseline is None or variant is None:
                continue
            row: dict[str, Any] = {
                "contrast": name,
                "case_users": case_users,
                "baseline": baseline_label,
                "variant": variant_label,
            }
            for metric in metrics:
                baseline_value = number(baseline.get(f"{metric}_mean"))
                variant_value = number(variant.get(f"{metric}_mean"))
                if baseline_value is None or variant_value is None:
                    continue
                delta = variant_value - baseline_value
                row[f"{metric}_baseline"] = baseline_value
                row[f"{metric}_variant"] = variant_value
                row[f"{metric}_delta"] = delta
                row[f"{metric}_delta_percent"] = (
                    100.0 * delta / baseline_value if baseline_value else None
                )
            rows.append(row)
    return rows


def best_cases(aggregate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate_rows:
        grouped[int(row["case_users"])].append(row)
    result = []
    for users, rows in sorted(grouped.items()):
        candidates = [
            row for row in rows if number(row.get("makespan_s_mean")) is not None
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda row: float(row["makespan_s_mean"]))
        mean_value = float(best["makespan_s_mean"])
        std_value = number(best.get("makespan_s_std"))
        result.append(
            {
                "case_users": users,
                "case_label": best["case_label"],
                "makespan_s_mean": mean_value,
                "makespan_s_std": std_value,
                "makespan_coefficient_of_variation": (
                    std_value / mean_value
                    if std_value is not None and mean_value
                    else None
                ),
                "rounds": best["rounds"],
            }
        )
    return result


def v11_time_scope(root: Path) -> dict[str, Any] | None:
    v11 = root.parent / "large-1m-8m-u1-2-4-final-v11"
    case_path = v11 / "analysis" / "case_performance.csv"
    operator_path = v11 / "stage-summary" / "operator_metrics.csv"
    if not case_path.is_file() or not operator_path.is_file():
        return None
    cases = read_csv(case_path)
    operators = read_csv(operator_path)
    pagerank = []
    for users in (1, 2, 4):
        selected = [
            row
            for row in operators
            if f"native-nl-{users}u-" in str(row.get("request_id", ""))
            and "pagerank" in str(row.get("algorithm", ""))
        ]
        case = next(
            (row for row in cases if int(row.get("case_users", 0)) == users), {}
        )
        pagerank.append(
            {
                "case_users": users,
                "calls": len(selected),
                "gpu_kernel_ms_per_call": [
                    number(row.get("gpu_kernel_ms")) for row in selected
                ],
                "gpu_kernel_ms_sum": sum(
                    number(row.get("gpu_kernel_ms")) or 0.0 for row in selected
                ),
                "gpu_task_wall_s_per_call": [
                    number(row.get("task_wall_s")) for row in selected
                ],
                "gpu_task_wall_s_sum": sum(
                    number(row.get("task_wall_s")) or 0.0 for row in selected
                ),
                "case_makespan_s": number(case.get("makespan_s")),
            }
        )
    return {
        "source": str(v11),
        "pagerank": pagerank,
        "interpretation": (
            "kernel and task-wall sums are sums over PageRank calls in the "
            "concurrency case; they are neither per-call values nor case "
            "makespan and must not be added to makespan"
        ),
    }


def validate_formal_runs(
    run_metadata: list[dict[str, Any]],
    operator_rows: list[dict[str, Any]],
    result_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    validations = []
    for metadata in run_metadata:
        run_dir = str(metadata["run_dir"])
        # The stress-run summary retains the explicitly labelled warm-up
        # operator metrics for auditability.  Formal work is exactly two graph
        # calls per recorded request and is filtered by request-id class here.
        expected_calls = int(metadata.get("requests") or 0) * 2
        result_mode = str(metadata.get("result_mode"))
        expected_returned = 10 if result_mode == "topk" else 1_000_000
        formal_results = [
            row
            for row in result_rows
            if str(row.get("run_dir")) == run_dir
            and row.get("measurement_class") == "formal"
        ]
        formal_operators = [
            row
            for row in operator_rows
            if str(row.get("run_dir")) == run_dir
            and row.get("measurement_class") == "formal"
        ]
        errors: list[str] = []
        if not metadata.get("per_request_native_verified"):
            errors.append("summary did not verify exactly one BC and one PageRank")
        if len(formal_results) != expected_calls:
            errors.append(
                f"formal result rows {len(formal_results)} != calls {expected_calls}"
            )
        if len(formal_operators) != expected_calls:
            errors.append(
                f"formal operator rows {len(formal_operators)} != calls {expected_calls}"
            )
        for row in formal_results:
            algorithm = str(row.get("algorithm"))
            effective_mode = str(row.get("result_mode_effective"))
            if effective_mode != result_mode:
                errors.append(f"{algorithm}: effective mode {effective_mode}")
            if integer(row.get("full_result_items")) != 1_000_000:
                errors.append(f"{algorithm}: full result size mismatch")
            if integer(row.get("returned_items")) != expected_returned:
                errors.append(f"{algorithm}: returned item count mismatch")
            if integer(row.get("graph_algorithm_call_count")) != 1:
                errors.append(f"{algorithm}: graph algorithm count mismatch")
            expected_topk_count = 1 if result_mode == "topk" else 0
            if integer(row.get("topk_operation_count")) != expected_topk_count:
                errors.append(f"{algorithm}: Top-K operation count mismatch")
            if "pagerank" in algorithm:
                if integer(row.get("gpu_result_d2h_bytes")) != 8_000_000:
                    errors.append("PageRank: full-vector D2H byte count mismatch")
                if str(row.get("gpu_result_d2h_reduced")).lower() != "false":
                    errors.append("PageRank: D2H unexpectedly marked reduced")
        expected_threads = int(metadata.get("cpu_threads_per_bc") or 0)
        for row in formal_operators:
            if "betweenness" not in str(row.get("algorithm")):
                continue
            if integer(row.get("native_threads")) != expected_threads:
                errors.append("BC: actual OpenMP thread count mismatch")
        validations.append(
            {
                "run_dir": run_dir,
                "case_label": metadata.get("case_label"),
                "formal_operator_calls": len(formal_operators),
                "expected_operator_calls": expected_calls,
                "passed": not errors,
                "errors": sorted(set(errors)),
            }
        )
    return validations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    run_dirs = sorted(path.parent for path in (root / "runs").glob("*/*/summary.json"))
    if not run_dirs:
        raise SystemExit(f"no v12 runs found under {root / 'runs'}")

    case_rows: list[dict[str, Any]] = []
    operator_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    run_metadata: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        configuration = summary.get("configuration", {})
        relative = str(run_dir.relative_to(root))
        common = {
            "run_dir": relative,
            "case_label": configuration.get("case_label"),
            "result_mode": configuration.get("result_mode"),
            "cpu_threads_per_bc": configuration.get("threads"),
            "cpu_workers": configuration.get("max_concurrent_native"),
            "cpu_affinity": json.dumps(
                configuration.get("process_cpu_affinity", []), separators=(",", ":")
            ),
        }
        for row in read_csv(run_dir / "analysis" / "case_performance.csv"):
            case_rows.append({**common, **row})
        for row in read_csv(run_dir / "analysis" / "operator_metrics.csv"):
            operator_rows.append(
                {
                    **common,
                    "measurement_class": measurement_class(row.get("request_id")),
                    **request_scope(row.get("request_id")),
                    **row,
                }
            )
        for row in read_csv(run_dir / "analysis" / "result_path_breakdown.csv"):
            result_rows.append(
                {
                    **common,
                    "measurement_class": measurement_class(row.get("request_id")),
                    **row,
                }
            )
        run_metadata.append(
            {
                **common,
                "requests": summary.get("requests"),
                "successful": summary.get("successful"),
                "native_operator_calls_including_warmup": summary.get(
                    "native_operator_calls"
                ),
                "formal_expected_native_operator_calls": 2
                * int(summary.get("requests") or 0),
                "per_request_native_verified": summary.get(
                    "per_request_native_verified"
                ),
            }
        )

    write_csv(root / "case_performance.csv", case_rows)
    write_csv(root / "operator_metrics.csv", operator_rows)
    write_csv(root / "result_path_breakdown.csv", result_rows)
    operator_summary_rows = summarize_operators(operator_rows)
    write_csv(root / "operator_summary.csv", operator_summary_rows)

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        grouped[(str(row.get("case_label")), int(row["case_users"]))].append(row)
    metric_names = (
        "makespan_s",
        "throughput_requests_per_s",
        "latency_mean_s",
        "latency_p95_s",
        "llm_total_s_sum",
        "llm_inference_s_sum",
        "llm_queue_s_sum",
        "mcp_executor_queue_wait_s_sum",
        "native_admission_wait_s_sum",
        "native_kernel_wall_s_sum",
        "native_service_wall_s_sum",
        "gpu_task_wall_s_sum",
        "gpu_kernel_ms_sum",
        "gpu_result_d2h_ms_sum",
        "gpu_result_d2h_bytes_sum",
        "topk_selection_s_sum",
        "cpp_to_python_s_sum",
        "python_serialize_s_sum",
        "json_encode_s_sum",
        "client_parse_s_sum",
        "mcp_response_bytes_sum",
        "mcp_round_trip_s_sum",
        "python_postprocess_s_sum",
        "external_yigraph_cpu_cores_mean",
        "external_yigraph_cpu_cores_p95",
        "external_yigraph_cpu_cores_max",
        "external_yigraph_thread_count_mean",
        "external_gpu_device_util_percent_mean",
        "external_gpu_device_util_percent_p95",
        "external_gpu_device_util_percent_max",
        "external_yigraph_gpu_memory_mib_mean",
        "external_ollama_gpu_device_util_percent_mean",
        "external_ollama_gpu_device_util_percent_p95",
        "external_ollama_gpu_memory_mib_mean",
    )
    aggregate_rows: list[dict[str, Any]] = []
    for (label, users), rows in sorted(grouped.items()):
        aggregate: dict[str, Any] = {
            "case_label": label,
            "case_users": users,
            "rounds": len(rows),
            "requests_total": sum(int(row["requests"]) for row in rows),
        }
        for metric in metric_names:
            values = [value for row in rows if (value := number(row.get(metric))) is not None]
            aggregate[f"{metric}_mean"] = mean(values) if values else None
            aggregate[f"{metric}_std"] = pstdev(values) if len(values) > 1 else None
            aggregate[f"{metric}_min"] = min(values) if values else None
            aggregate[f"{metric}_max"] = max(values) if values else None
        aggregate_rows.append(aggregate)
    write_csv(root / "case_summary.csv", aggregate_rows)
    contrast_rows = factorial_contrasts(aggregate_rows)
    write_csv(root / "factorial_contrasts.csv", contrast_rows)

    correctness_path = root / "correctness" / "native_topk_reference.json"
    correctness = (
        json.loads(correctness_path.read_text(encoding="utf-8"))
        if correctness_path.is_file()
        else None
    )
    concurrency_path = root / "correctness" / "cpu_budget_concurrency.csv"
    cpu_budget_concurrency = read_csv(concurrency_path)
    formal_validations = validate_formal_runs(
        run_metadata, operator_rows, result_rows
    )

    analysis: dict[str, Any] = {
        "runs": run_metadata,
        "case_rounds": case_rows,
        "case_summary": aggregate_rows,
        "operator_summary": operator_summary_rows,
        "factorial_contrasts": contrast_rows,
        "best_case_by_user_count": best_cases(aggregate_rows),
        "correctness": correctness,
        "controlled_cpu_budget_concurrency": cpu_budget_concurrency,
        "formal_run_validations": formal_validations,
        "all_formal_runs_valid": all(
            validation["passed"] for validation in formal_validations
        ),
        "v11_time_scope": v11_time_scope(root),
        "design": {
            "A_full_cpu_s": "full output; one CPU worker; 20 OpenMP threads",
            "B_topk_cpu_s": "host C++ Top-K; one CPU worker; 20 OpenMP threads",
            "C_full_cpu_p": "full output; two CPU workers; 10 OpenMP threads each",
            "D_topk_cpu_p": "host C++ Top-K; two CPU workers; 10 OpenMP threads each",
            "fixed_cpu_set": "logical CPUs 0-19: one SMT thread from each of 20 physical cores across two NUMA nodes",
            "gpu_placement": "native graph CUDA uses physical GPU 0; Ollama uses physical GPU 1",
            "pagerank_topk_location": "host C++ after full score-vector D2H; D2H bytes are not reduced",
        },
        "timing_scopes": {
            "mcp_executor_queue_wait_s": "MCP submission until its fixed CPU/GPU executor worker starts",
            "native_admission_wait_s": "native submission until its fixed CPU/GPU admission worker starts",
            "native_kernel_wall_s": "host wall around the native graph-algorithm C ABI; CUDA includes allocation, CSR H2D, kernels, and final result D2H",
            "native_service_wall_s": "native worker interval including algorithm, BC rescaling, Top-K selection, and C++-to-Python result materialization",
            "gpu_kernel_ms": "CUDA events around PageRank iteration work; excludes the final rank-vector D2H but includes convergence-scalar synchronization",
            "gpu_result_d2h_ms": "CUDA events around the final full rank-vector copy on the default stream; not overlapped with host Top-K",
            "json_encode_s": "one server-side encoding of the response payload; fixed-width metric placeholders avoid a second full encoding",
            "mcp_round_trip_s": "client call wall including server service, MCP framing/stdio, and client return; residuals are framework/protocol estimates, not pure network time",
            "llm_queue_s": "wait for the shared Reasoner semaphore before the blocking Ollama call is submitted",
        },
        "aggregation_semantics": {
            "case_round": (
                "one independently gated repetition; each user submits requests "
                "sequentially within the round"
            ),
            "suffix_sum": (
                "sum across concurrent calls in the round; never add these work "
                "totals to the round makespan"
            ),
            "p95_caution": (
                "request-level P95 is descriptive only for this small sample; "
                "round-to-round min/max/std are reported separately"
            ),
        },
    }
    (root / "performance_analysis.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    preferred = [
        run_dir
        for run_dir in run_dirs
        if "4u" in run_dir.parts[-2] and run_dir.name.startswith("D_")
    ]
    timeline_source = (preferred or run_dirs)[0]
    for extension in ("png", "svg"):
        source = timeline_source / f"timeline.{extension}"
        if source.is_file():
            shutil.copy2(source, root / f"timeline.{extension}")
    (root / "timeline_source.json").write_text(
        json.dumps(
            {
                "source": str(timeline_source.relative_to(root)),
                "scope": "representative request timeline; factorial comparison is in case_summary.csv",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "runs": len(run_dirs),
                "case_rounds": len(case_rows),
                "operators": len(operator_rows),
                "root": str(root),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
