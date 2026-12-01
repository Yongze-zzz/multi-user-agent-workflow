#!/usr/bin/env python3
"""Validate an Ollama instruct model with frozen Figure-1 LLM inputs.

This diagnostic intentionally runs against an already-started Ollama service.
It is usable when CUDA/NVML is unavailable and therefore validates model
identity, non-thinking behavior, planner JSON, and representative history
responses only.  Its timings are not eligible for Figure-1 performance data.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from aag.utils.parse_json import extract_json_from_response
from scripts.diagnose_grouped_llm_decode import _replay_inputs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "results/grouped-figure1-ctx8k-20261130/runs/"
    "precheck-static-cc-N1/group-0/requests.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/grouped-figure1-instruct-model-validation-20261130"
    / "validation.json"
)
EXPECTED_PLANNER_SUBQUERIES = {
    "A1-planner": 1,
    "C1-planner": 3,
}


def _post_json(host: str, endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{host.rstrip('/')}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _identity(show: dict[str, Any]) -> dict[str, Any]:
    info = show.get("model_info") or {}
    finetune = str(info.get("general.finetune") or "")
    name = str(info.get("general.name") or "")
    template = str(show.get("template") or "")
    return {
        "general_name": name,
        "general_finetune": finetune,
        "parameter_count": info.get("general.parameter_count"),
        "quantization_level": (show.get("details") or {}).get("quantization_level"),
        "template_forces_think_prefix": template.rstrip().endswith("<think>"),
        "is_instruct_not_thinking": (
            "instruct" in f"{name} {finetune}".lower()
            and "thinking" not in f"{name} {finetune}".lower()
        ),
    }


def _semantic_check(
    input_id: str, stage: str, content: str
) -> tuple[bool, str | None]:
    if not content.strip():
        return False, "empty content"
    if stage != "planner":
        return True, None
    try:
        plan = extract_json_from_response(content)
    except Exception as exception:
        return False, f"invalid planner JSON: {exception!r}"
    subqueries = plan.get("subqueries") if isinstance(plan, dict) else None
    if not isinstance(subqueries, list) or not subqueries:
        return False, "planner JSON has no subqueries"
    expected_count = EXPECTED_PLANNER_SUBQUERIES.get(input_id)
    if expected_count is not None and len(subqueries) != expected_count:
        return False, (
            f"planner DAG drift: expected {expected_count} subqueries, "
            f"got {len(subqueries)}"
        )
    for subquery in subqueries:
        if not isinstance(subquery, dict) or not str(subquery.get("id") or ""):
            return False, "planner subquery is missing an id"
        if not str(subquery.get("query") or ""):
            return False, "planner subquery is missing query text"
        if not isinstance(subquery.get("depends_on"), list):
            return False, "planner subquery is missing depends_on list"
    return True, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="http://127.0.0.1:11680")
    parser.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--planner-budget", type=int, default=768)
    parser.add_argument("--history-budget", type=int, default=768)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    show = _post_json(
        args.host,
        "/api/show",
        {"model": args.model, "verbose": False},
        args.timeout,
    )
    identity = _identity(show)
    rows: list[dict[str, Any]] = []
    for replay in _replay_inputs(args.source):
        stage = str(replay["stage"])
        budget = args.planner_budget if stage == "planner" else args.history_budget
        payload: dict[str, Any] = {
            "model": args.model,
            "messages": replay["messages"],
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "num_ctx": args.context_window,
                "num_gpu": 0,
                "num_predict": budget,
                "temperature": 0,
            },
        }
        if stage == "planner":
            payload["format"] = "json"
        started = time.monotonic()
        response = _post_json(args.host, "/api/chat", payload, args.timeout)
        wall_s = time.monotonic() - started
        message = response.get("message") or {}
        content = str(message.get("content") or "")
        thinking = str(message.get("thinking") or "")
        semantic_ok, semantic_error = _semantic_check(
            str(replay["input_id"]), stage, content
        )
        no_thinking = not thinking.strip() and "<think>" not in content.lower()
        rows.append(
            {
                "input_id": replay["input_id"],
                "stage": stage,
                "budget": budget,
                "wall_s": wall_s,
                "prompt_tokens": int(response.get("prompt_eval_count") or 0),
                "completion_tokens": int(response.get("eval_count") or 0),
                "prefill_s": float(response.get("prompt_eval_duration") or 0) / 1e9,
                "decode_s": float(response.get("eval_duration") or 0) / 1e9,
                "done_reason": response.get("done_reason"),
                "semantic_ok": semantic_ok,
                "semantic_error": semantic_error,
                "no_thinking": no_thinking,
                "thinking_chars": len(thinking),
                "content": content,
            }
        )

    result = {
        "diagnostic_only": True,
        "gpu_performance_validated": False,
        "model": args.model,
        "source": str(args.source.resolve()),
        "identity": identity,
        "all_semantic_ok": all(bool(row["semantic_ok"]) for row in rows),
        "all_no_thinking": all(bool(row["no_thinking"]) for row in rows),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if (
        identity["is_instruct_not_thinking"]
        and not identity["template_forces_think_prefix"]
        and result["all_semantic_ok"]
        and result["all_no_thinking"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
