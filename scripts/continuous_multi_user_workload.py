#!/usr/bin/env python3
"""Frozen three-turn AMLSim workload for continuous closed-loop experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


TYPE_ORDER = ("A", "B", "C", "D")


def _algorithm_clause(name: str, *, bc_k: int) -> str:
    if name == "pagerank":
        return (
            "使用固定参数 alpha=0.85、max_iter=100、tol=1e-6、weight=None"
        )
    if name == "betweenness_centrality":
        return (
            f"使用固定采样参数 k={bc_k}、normalized=True、weight=None、"
            "endpoints=False、seed=42"
        )
    raise ValueError(name)


def build_workload(*, top_k: int = 10, bc_k: int = 512) -> dict[str, Any]:
    """Return 16 sessions (48 fixed user turns) in A/B/C/D supply order."""
    if top_k < 1 or bc_k < 1:
        raise ValueError("top_k and bc_k must be positive")
    pr = _algorithm_clause("pagerank", bc_k=bc_k)
    bc = _algorithm_clause("betweenness_centrality", bc_k=bc_k)
    lead_ins = (
        "请直接分析当前 AMLSim 交易图。",
        "针对当前 AMLSim 账户交易网络，",
        "请对已加载的 AMLSim 有向交易图进行复核。",
        "在当前 AMLSim 交易网络上，",
    )

    def sessions_for_variant(variant: int) -> list[dict[str, Any]]:
        lead = lead_ins[variant]
        suffix = (
            "请按账户 ID 和分数给出紧凑结果。"
            if variant % 2 == 0
            else "结果只保留账户 ID、分数和明确的排名。"
        )
        return [
            {
                "user_type": "A",
                "variant": variant + 1,
                "turns": [
                    {
                        "turn_id": 1,
                        "text": f"{lead}计算 PageRank，{pr}，列出排名前 {top_k} 的账户及分数。{suffix}",
                        "expected_algorithms": ["run_pagerank"],
                    },
                    {
                        "turn_id": 2,
                        "text": f"请再计算介数中心性，{bc}，列出前 {top_k} 的账户，并比较与上一轮榜单有哪些共同账户。",
                        "expected_algorithms": ["run_betweenness_centrality"],
                    },
                    {
                        "turn_id": 3,
                        "text": "在刚才的共同账户中，哪些账户在两份榜单中的排名差异最大？请只依据已得到的结果说明；没有共同账户就明确说明，不要重新计算图算法。",
                        "expected_algorithms": [],
                    },
                ],
            },
            {
                "user_type": "B",
                "variant": variant + 1,
                "turns": [
                    {
                        "turn_id": 1,
                        "text": f"{lead}哪些账户更像连接其他账户的桥梁？请计算介数中心性，{bc}，列出前 {top_k} 的账户及分数。{suffix}",
                        "expected_algorithms": ["run_betweenness_centrality"],
                    },
                    {
                        "turn_id": 2,
                        "text": "刚才排名第一和第二的账户，介数中心性分数相差多少？请基于上一轮真实结果解释，不要重新运行图算法。",
                        "expected_algorithms": [],
                    },
                    {
                        "turn_id": 3,
                        "text": f"请计算 PageRank，{pr}，检查第一轮名单里有多少账户也进入 PageRank 前 {top_k}，并列出它们。",
                        "expected_algorithms": ["run_pagerank"],
                    },
                ],
            },
            {
                "user_type": "C",
                "variant": variant + 1,
                "turns": [
                    {
                        "turn_id": 1,
                        "text": f"{lead}分别计算 PageRank（{pr}）和介数中心性（{bc}）前 {top_k} 名，并比较两份名单。{suffix}",
                        "expected_algorithms": [
                            "run_betweenness_centrality",
                            "run_pagerank",
                        ],
                    },
                    {
                        "turn_id": 2,
                        "text": "依据上一轮真实结果，把账户分为同时上榜、仅上 PageRank 榜、仅上介数中心性榜三组；不要重新计算图算法。",
                        "expected_algorithms": [],
                    },
                    {
                        "turn_id": 3,
                        "text": "请根据这三组的差异写一段分析摘要，区分影响力和桥接作用；仅凭中心性不能认定账户违法。只引用已有结果，不要重新计算。",
                        "expected_algorithms": [],
                    },
                ],
            },
            {
                "user_type": "D",
                "variant": variant + 1,
                "turns": [
                    {
                        "turn_id": 1,
                        "text": f"{lead}建立复核候选名单：计算 PageRank（{pr}）与介数中心性（{bc}），提供各自前 {top_k} 名。{suffix}",
                        "expected_algorithms": [
                            "run_betweenness_centrality",
                            "run_pagerank",
                        ],
                    },
                    {
                        "turn_id": 2,
                        "text": "从刚才两份名单的交集中，按介数中心性分数选出最多 5 个候选账户；没有交集就明确说明。只使用上一轮结果，不要重新计算。",
                        "expected_algorithms": [],
                    },
                    {
                        "turn_id": 3,
                        "text": "将刚才筛选的账户整理成复核摘要，只引用已有分数和排名，说明还缺少哪些业务证据；不要重新运行图算法。",
                        "expected_algorithms": [],
                    },
                ],
            },
        ]

    sessions: list[dict[str, Any]] = []
    # Interleave A/B/C/D for each wording variant instead of grouping types.
    for variant in range(4):
        sessions.extend(sessions_for_variant(variant))
    for index, session in enumerate(sessions):
        session["template_id"] = f"{session['user_type']}{session['variant']}"
        session["supply_index"] = index
    payload: dict[str, Any] = {
        "schema_version": 1,
        "description": (
            "Frozen 16-session/48-turn AMLSim natural-language workload; "
            "A/B/C/D interleaved, three real-history turns per session"
        ),
        "top_k": top_k,
        "betweenness_k": bc_k,
        "session_count": len(sessions),
        "turn_count": sum(len(session["turns"]) for session in sessions),
        "sessions": sessions,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def validate_workload(payload: dict[str, Any]) -> None:
    sessions = payload.get("sessions") or []
    if len(sessions) != 16:
        raise ValueError("workload must contain exactly 16 sessions")
    if sum(len(session.get("turns") or []) for session in sessions) != 48:
        raise ValueError("workload must contain exactly 48 turns")
    expected_order = [kind for _variant in range(4) for kind in TYPE_ORDER]
    actual_order = [str(session.get("user_type")) for session in sessions]
    if actual_order != expected_order:
        raise ValueError(f"workload supply order mismatch: {actual_order}")
    for session in sessions:
        if [turn.get("turn_id") for turn in session["turns"]] != [1, 2, 3]:
            raise ValueError(f"invalid turns in {session.get('template_id')}")


def write_frozen_workload(path: Path, *, top_k: int = 10, bc_k: int = 512) -> dict[str, Any]:
    payload = build_workload(top_k=top_k, bc_k=bc_k)
    validate_workload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        validate_workload(existing)
        if existing != payload:
            raise FileExistsError(f"refusing to replace a different workload: {path}")
        return existing
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def render_query(user_text: str, history: list[dict[str, str]]) -> str:
    """Render real session history while clearly delimiting the current turn."""
    if not history:
        return user_text
    transcript = []
    for index, turn in enumerate(history, 1):
        transcript.append(f"Turn {index} user:\n{turn['user']}")
        transcript.append(f"Turn {index} assistant:\n{turn['assistant']}")
    return (
        "This is a continuing three-turn user session. The conversation history "
        "below contains actual prior answers and is read-only evidence. Execute a "
        "graph algorithm only when the CURRENT_USER_REQUEST explicitly asks to "
        "compute it; an algorithm name appearing only in history is not a new tool "
        "request.\n\n<CONVERSATION_HISTORY>\n"
        + "\n\n".join(transcript)
        + "\n</CONVERSATION_HISTORY>\n\n<CURRENT_USER_REQUEST>\n"
        + user_text
        + "\n</CURRENT_USER_REQUEST>"
    )

