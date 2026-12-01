#!/usr/bin/env python3
"""Replay frozen Figure-1 LLM inputs under same-GPU and split-GPU MPS.

This is a diagnostic only.  It never runs graph operators and its rows are not
eligible for the paper throughput figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from aag.reasoner.prompt_template.llm_prompt_en import (
    general_query_prompt,
    plan_subqueries_prompt,
)
from aag.utils.parse_json import extract_json_from_response
from scripts.diagnose_n4_minimal import (
    assert_target_idle,
    clean_env,
    gpu_snapshot,
    start_mps,
    stop_mps,
    terminate,
    write_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "results/grouped-figure1-four-gpu-20261130/llm-diagnostic"
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "results/grouped-figure1-ctx8k-20261130/runs/"
    "precheck-static-cc-N1/group-0/requests.csv"
)
DEFAULT_MODELS = Path("/home/hdd/yongze/yigraph-workspace/ollama-v12/models")
DEFAULT_GPU_UUIDS = (
    "GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764",
    "GPU-3189062c-2d1f-bf65-d48e-8b48491e08b3",
)
# GPU 0 and GPU 1 are both NUMA-0 devices on this host.  Keep two disjoint,
# fixed local CPU groups in both diagnostic conditions so only GPU colocation
# changes.
CPUSETS = (tuple(range(0, 8)), tuple(range(8, 16)))
INPUT_SELECTION = {
    "A": (1, "planner"),
    "B": (2, "history"),
    "C": (1, "planner"),
    "D": (2, "history"),
}
COMPACT_PLANNER_PROMPT = """You are a graph-workflow planner.
Return exactly one JSON object and no prose, Markdown, analysis, or reasoning.
Use this schema: {{"subqueries":[{{"id":"q1","query":"...","depends_on":[]}}]}}
Create one subquery per explicitly requested graph algorithm. Preserve every
algorithm name and numeric parameter. Keep dependencies only when one result is
required by another subquery. Ranking, comparison, and formatting may remain in
the same subquery as their graph algorithm.

USER_REQUEST:
{query}
"""


def _csv_strings(value: str) -> list[str]:
    result = [part.strip() for part in value.split(",") if part.strip()]
    if not result:
        raise argparse.ArgumentTypeError("expected comma-separated values")
    return result


def _budgets(value: str) -> list[int | None]:
    result: list[int | None] = []
    for part in _csv_strings(value):
        if part.lower() == "unbounded":
            result.append(None)
        else:
            parsed = int(part)
            if parsed <= 0:
                raise argparse.ArgumentTypeError("budgets must be positive")
            result.append(parsed)
    return result


def _cpuset(cpus: tuple[int, ...]) -> str:
    return ",".join(str(cpu) for cpu in cpus)


def _post_json(port: int, endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_ollama(port: int, process: subprocess.Popen[Any], timeout: float) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Ollama on port {port} exited with {process.returncode}"
            )
        try:
            with opener.open(f"http://127.0.0.1:{port}/api/tags", timeout=2):
                return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"Ollama on port {port} did not become ready")


def _replay_inputs(source: Path, *, compact_planner: bool = False) -> list[dict[str, Any]]:
    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    response_path = source.with_name("responses.jsonl")
    contextual_queries: dict[str, str] = {}
    if response_path.is_file():
        for line in response_path.read_text(encoding="utf-8").splitlines():
            response = json.loads(line)
            contextual_queries[str(response["request_id"])] = str(
                response.get("contextual_query") or response.get("user_text") or ""
            )
    selected: list[dict[str, Any]] = []
    for user_type, (turn_id, stage) in INPUT_SELECTION.items():
        matches = [
            row
            for row in rows
            if row["user_type"] == user_type and int(row["turn_id"]) == turn_id
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"expected one {user_type} turn {turn_id} row in {source}, got {len(matches)}"
            )
        row = matches[0]
        contextual_query = row.get("contextual_query") or contextual_queries.get(
            row["request_id"], row["user_text"]
        )
        if stage == "planner":
            planner_prompt = (
                COMPACT_PLANNER_PROMPT.format(query=contextual_query)
                if compact_planner
                else plan_subqueries_prompt.format(query=contextual_query)
            )
            messages = [
                {
                    "role": "user",
                    "content": planner_prompt,
                }
            ]
        else:
            messages = [
                {"role": "system", "content": general_query_prompt},
                {"role": "user", "content": contextual_query},
            ]
        selected.append(
            {
                "input_id": f"{user_type}{turn_id}-{stage}",
                "user_type": user_type,
                "turn_id": turn_id,
                "stage": stage,
                "source_request_id": row["request_id"],
                "messages": messages,
                "input_chars": sum(len(message["content"]) for message in messages),
            }
        )
    return selected


def _serve_env(base: dict[str, str], port: int, models: Path) -> dict[str, str]:
    env = dict(base)
    env.update(
        {
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50",
            "OLLAMA_VULKAN": "false",
            "OLLAMA_LLM_LIBRARY": "cuda_v12",
            "OLLAMA_HOST": f"127.0.0.1:{port}",
            "OLLAMA_MODELS": str(models),
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_KEEP_ALIVE": "-1",
            "OLLAMA_FLASH_ATTENTION": "1",
        }
    )
    return env


def _gpu_snapshot_with_retry(gpu_uuid: str, attempts: int = 5) -> dict[str, Any]:
    """Tolerate transient NVML exit 6 while an MPS server is coming online."""

    last_exception: Exception | None = None
    for attempt in range(attempts):
        try:
            return gpu_snapshot(gpu_uuid)
        except subprocess.CalledProcessError as exception:
            last_exception = exception
            if attempt + 1 < attempts:
                time.sleep(1.0)
    assert last_exception is not None
    raise last_exception


def _preload(port: int, model: str, context_window: int, timeout: float) -> dict[str, Any]:
    return _post_json(
        port,
        "/api/generate",
        {
            "model": model,
            "prompt": "Reply READY.",
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "num_ctx": context_window,
                "num_gpu": 999,
                "num_predict": 4,
                "temperature": 0,
            },
        },
        timeout,
    )


def _one_call(
    *,
    port: int,
    replay: dict[str, Any],
    budget: int | None,
    model: str,
    context_window: int,
    timeout: float,
    barrier: threading.Barrier,
    qwen_no_think_control: bool,
    assistant_prefill: bool,
    json_format: bool,
    raw_prefill: bool,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "num_ctx": context_window,
        "num_gpu": 999,
        "temperature": 0,
    }
    if budget is not None:
        options["num_predict"] = budget
    messages = [dict(message) for message in replay["messages"]]
    if qwen_no_think_control and messages:
        messages[-1]["content"] = messages[-1]["content"].rstrip() + "\n/no_think"
    if assistant_prefill and not raw_prefill:
        messages.append(
            {"role": "assistant", "content": "<think>\n\n</think>\n\n"}
        )
    if raw_prefill:
        prompt = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        endpoint = "/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "keep_alive": -1,
            "options": options,
        }
    else:
        endpoint = "/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": options,
        }
        if json_format and replay["stage"] == "planner":
            payload["format"] = "json"
    barrier.wait(timeout=timeout)
    started_ns = time.time_ns()
    try:
        response = _post_json(port, endpoint, payload, timeout)
        ended_ns = time.time_ns()
        message = response.get("message") or {}
        content = str(
            response.get("response") if raw_prefill else message.get("content") or ""
        )
        thinking = "" if raw_prefill else str(message.get("thinking") or "")
        eval_count = int(response.get("eval_count") or 0)
        eval_s = float(response.get("eval_duration") or 0) / 1e9
        prompt_eval_s = float(response.get("prompt_eval_duration") or 0) / 1e9
        semantic_ok = bool(content.strip())
        if replay["stage"] == "planner":
            try:
                plan = extract_json_from_response(content)
                semantic_ok = bool(plan.get("subqueries"))
            except Exception:
                semantic_ok = False
        return {
            "status": "success",
            "started_ns": started_ns,
            "ended_ns": ended_ns,
            "wall_s": (ended_ns - started_ns) / 1e9,
            "prompt_tokens": int(response.get("prompt_eval_count") or 0),
            "completion_tokens": eval_count,
            "prefill_s": prompt_eval_s,
            "decode_s": eval_s,
            "decode_tokens_per_s": eval_count / eval_s if eval_s > 0 else None,
            "load_s": float(response.get("load_duration") or 0) / 1e9,
            "done_reason": response.get("done_reason"),
            "content_chars": len(content),
            "thinking_chars": len(thinking),
            "semantic_ok": semantic_ok,
            "content": content,
            "thinking": thinking,
        }
    except Exception as exception:
        ended_ns = time.time_ns()
        return {
            "status": "error",
            "started_ns": started_ns,
            "ended_ns": ended_ns,
            "wall_s": (ended_ns - started_ns) / 1e9,
            "error": repr(exception),
            "semantic_ok": False,
        }


def _run_condition(
    *,
    root: Path,
    condition: str,
    repeat: int,
    budget: int | None,
    gpu_uuids: list[str],
    inputs: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    control_label = (
        "assistant-prefill"
        if args.assistant_prefill
        else "no-think"
        if args.qwen_no_think_control
        else "api-think-false"
    )
    if args.json_format:
        control_label += "-json"
    if args.compact_planner:
        control_label += "-compact"
    if args.raw_prefill:
        control_label += "-raw-prefill"
    case_name = (
        f"{condition}-r{repeat}-budget-{budget or 'unbounded'}-{control_label}"
    )
    case_dir = root / "runs" / case_name
    if case_dir.exists():
        rows_path = case_dir / "rows.json"
        if rows_path.exists():
            return json.loads(rows_path.read_text(encoding="utf-8"))
        case_dir.rename(case_dir.with_name(case_dir.name + f"-invalid-{int(time.time())}"))
    case_dir.mkdir(parents=True)

    selected_gpus = [gpu_uuids[0], gpu_uuids[0]] if condition == "same-card" else gpu_uuids[:2]
    for gpu_uuid in sorted(set(selected_gpus)):
        assert_target_idle(gpu_uuid)

    mps_environments: dict[str, tuple[dict[str, str], Path]] = {}
    processes: list[subprocess.Popen[Any]] = []
    handles: list[Any] = []
    ports = [args.base_port + repeat * 20, args.base_port + repeat * 20 + 1]
    rows: list[dict[str, Any]] = []
    try:
        for gpu_index, gpu_uuid in enumerate(dict.fromkeys(selected_gpus)):
            mps_dir = case_dir / f"mps-{gpu_index}"
            mps_dir.mkdir(parents=True)
            mps_environments[gpu_uuid] = (start_mps(mps_dir, gpu_uuid), mps_dir)

        for user_id, (gpu_uuid, port, cpus) in enumerate(
            zip(selected_gpus, ports, CPUSETS, strict=True)
        ):
            base_env = mps_environments[gpu_uuid][0]
            env = _serve_env(base_env, port, args.models)
            log_handle = (case_dir / f"ollama-user-{user_id}.log").open(
                "w", encoding="utf-8"
            )
            handles.append(log_handle)
            process = subprocess.Popen(
                [
                    "taskset",
                    "-c",
                    _cpuset(cpus),
                    "/usr/local/bin/ollama",
                    "serve",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            _wait_ollama(port, process, args.service_timeout)
            _preload(port, args.model, args.context_window, args.request_timeout)

        write_json(
            case_dir / "resource_proof.json",
            {
                "condition": condition,
                "budget": budget,
                "mps_active_thread_percentage": 50,
                "users": [
                    {
                        "user_id": user_id,
                        "gpu_uuid": selected_gpus[user_id],
                        "cpus": list(CPUSETS[user_id]),
                        "ollama_pid": processes[user_id].pid,
                        "port": ports[user_id],
                    }
                    for user_id in range(2)
                ],
                "gpu_snapshots": {
                    uuid: _gpu_snapshot_with_retry(uuid)
                    for uuid in sorted(set(selected_gpus))
                },
            },
        )

        for replay in inputs:
            barrier = threading.Barrier(2)
            call_rows: list[dict[str, Any] | None] = [None, None]

            def worker(user_id: int) -> None:
                call_rows[user_id] = _one_call(
                    port=ports[user_id],
                    replay=replay,
                    budget=budget,
                    model=args.model,
                    context_window=args.context_window,
                    timeout=args.request_timeout,
                    barrier=barrier,
                    qwen_no_think_control=args.qwen_no_think_control,
                    assistant_prefill=args.assistant_prefill,
                    json_format=args.json_format,
                    raw_prefill=args.raw_prefill,
                )

            threads = [threading.Thread(target=worker, args=(index,)) for index in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(args.request_timeout + 5)
            if any(thread.is_alive() for thread in threads):
                raise TimeoutError(f"replay threads did not finish for {replay['input_id']}")
            for user_id, call_row in enumerate(call_rows):
                if call_row is None:
                    raise RuntimeError("missing replay result")
                rows.append(
                    {
                        **call_row,
                        "condition": condition,
                        "repeat": repeat,
                        "budget": budget if budget is not None else "unbounded",
                        "user_id": user_id,
                        "gpu_uuid": selected_gpus[user_id],
                        "input_id": replay["input_id"],
                        "stage": replay["stage"],
                        "qwen_no_think_control": args.qwen_no_think_control,
                        "assistant_prefill": args.assistant_prefill,
                        "json_format": args.json_format,
                        "compact_planner": args.compact_planner,
                        "raw_prefill": args.raw_prefill,
                    }
                )
        write_json(case_dir / "rows.json", rows)
        return rows
    finally:
        for process in processes:
            terminate(process)
        for handle in handles:
            handle.close()
        for environment, mps_dir in mps_environments.values():
            stop_mps(environment, mps_dir)


def _summarize(root: Path, rows: list[dict[str, Any]]) -> None:
    csv_fields = [
        "condition", "repeat", "budget", "qwen_no_think_control", "assistant_prefill", "json_format", "compact_planner", "raw_prefill", "user_id", "gpu_uuid", "input_id",
        "stage", "status", "semantic_ok", "prompt_tokens", "completion_tokens",
        "prefill_s", "decode_s", "decode_tokens_per_s", "wall_s", "done_reason",
        "content_chars", "thinking_chars", "error",
    ]
    with (root / "llm_decode_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["condition"]), str(row["budget"]), str(row["stage"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (condition, budget, stage), group in sorted(grouped.items()):
        successful = [row for row in group if row["status"] == "success"]
        summary.append(
            {
                "condition": condition,
                "budget": budget,
                "stage": stage,
                "success_count": len(successful),
                "total_count": len(group),
                "semantic_success_count": sum(bool(row["semantic_ok"]) for row in successful),
                "mean_prompt_tokens": statistics.fmean(
                    float(row["prompt_tokens"]) for row in successful
                ) if successful else None,
                "mean_completion_tokens": statistics.fmean(
                    float(row["completion_tokens"]) for row in successful
                ) if successful else None,
                "mean_prefill_s": statistics.fmean(
                    float(row["prefill_s"]) for row in successful
                ) if successful else None,
                "mean_decode_s": statistics.fmean(
                    float(row["decode_s"]) for row in successful
                ) if successful else None,
                "mean_decode_tokens_per_s": statistics.fmean(
                    float(row["decode_tokens_per_s"]) for row in successful
                ) if successful else None,
                "mean_wall_s": statistics.fmean(
                    float(row["wall_s"]) for row in successful
                ) if successful else None,
            }
        )
    write_json(root / "llm_decode_summary.json", summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--stage", choices=("same-card", "split-card", "both"), default="both")
    parser.add_argument("--gpu-uuids", type=_csv_strings, default=list(DEFAULT_GPU_UUIDS))
    parser.add_argument("--budgets", type=_budgets, default=[None, 768])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--base-port", type=int, default=11600)
    parser.add_argument("--service-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument(
        "--qwen-no-think-control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="append Qwen3's /no_think switch to the final user message",
    )
    parser.add_argument(
        "--assistant-prefill",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="append Qwen's empty <think></think> assistant prefill",
    )
    parser.add_argument(
        "--json-format",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="request Ollama JSON grammar for planner replay inputs",
    )
    parser.add_argument(
        "--compact-planner",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="replace the legacy example-heavy planner prompt with a compact JSON-only prompt",
    )
    parser.add_argument(
        "--raw-prefill",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="use raw ChatML generation with an empty thinking assistant prefill",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if len(args.gpu_uuids) < 2:
        raise SystemExit("diagnostic requires at least two GPU UUIDs")
    if not args.source.is_file() or not args.models.is_dir():
        raise SystemExit("missing source requests.csv or Ollama model directory")
    inputs = _replay_inputs(args.source, compact_planner=args.compact_planner)
    write_json(root / "replay_inputs.json", inputs)
    write_json(
        root / "manifest.json",
        {
            "diagnostic_only": True,
            "source": str(args.source.resolve()),
            "gpu_uuids": args.gpu_uuids,
            "mps_active_thread_percentage": 50,
            "model": args.model,
            "context_window": args.context_window,
            "budgets": [budget if budget is not None else "unbounded" for budget in args.budgets],
            "repeats": args.repeats,
            "qwen_no_think_control": args.qwen_no_think_control,
            "assistant_prefill": args.assistant_prefill,
            "json_format": args.json_format,
            "compact_planner": args.compact_planner,
            "raw_prefill": args.raw_prefill,
            "environment_driver_is_read_from_each_gpu_snapshot": True,
        },
    )

    rows: list[dict[str, Any]] = []
    base_conditions = (
        [args.stage] if args.stage != "both" else ["same-card", "split-card"]
    )
    for repeat in range(1, args.repeats + 1):
        conditions = list(base_conditions)
        if repeat % 2 == 0:
            conditions.reverse()
        for budget in args.budgets:
            for condition in conditions:
                rows.extend(
                    _run_condition(
                        root=root,
                        condition=condition,
                        repeat=repeat,
                        budget=budget,
                        gpu_uuids=args.gpu_uuids,
                        inputs=inputs,
                        args=args,
                    )
                )
                _summarize(root, rows)
    write_json(root / "completed.json", {"row_count": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
