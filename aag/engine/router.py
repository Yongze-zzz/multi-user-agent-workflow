from enum import Enum
from dataclasses import dataclass
from typing import Optional
from aag.reasoner.model_deployment import Reasoner
from aag.reasoner.async_call import call_reasoner_async
from aag.reasoner.prompt_template.llm_prompt_en import query_router_prompt
from aag.utils.parse_json import extract_json_from_response
from aag.utils.stage_tracing import trace_stage

class QueryType(str, Enum):
    GRAPH = "graph"
    GRAPH_QUERY = "graph_query"  # 图查询（模板匹配查询）
    RAG = "rag"
    GENERAL = "general"


@dataclass
class RouteDecision:
    query_type: QueryType
    reason: str              # LLM 给出的简要理由（可用于 debug/log）    


class QueryRouter:
    def __init__(self, reasoner: Reasoner):
        self.reasoner = reasoner

    @trace_stage("llm.route_query")
    def route(
        self,
        query: str,
    ) -> RouteDecision:

        # Keep routing in one user message.  Some local Ollama/Qwen chat
        # templates enter a repetition loop when this compact JSON schema is
        # split across system + user messages, while the equivalent single
        # message is stable and preserves the same LLM routing semantics.
        messages = [
            {
                "role": "user",
                "content": f"{query_router_prompt}\nUser request:\n{query}",
            }
        ]

        raw = self.reasoner.chat(messages)

        try:
            # Small local models commonly wrap otherwise valid JSON in a
            # Markdown code fence. Use the project's tolerant JSON extractor
            # instead of treating that formatting difference as GENERAL text.
            data = extract_json_from_response(raw)
            if isinstance(data, str):
                # Compact local models may return the correct route as a JSON
                # string ("graph") instead of wrapping it in an object.
                qtype = QueryType(data.strip().lower())
                reason = "LLM returned a compact route label."
            else:
                qtype = QueryType(data.get("type", "general"))
                reason = data.get("reason", "")
        except Exception:
            compact_label = str(raw).strip().strip("\"'").lower()
            if compact_label in QueryType._value2member_map_:
                qtype = QueryType(compact_label)
                reason = "LLM returned a compact route label."
            else:
                qtype = QueryType.GENERAL
                reason = f"Failed to parse LLM output: {raw}"

        return RouteDecision(query_type=qtype, reason=reason)

    async def route_async(self, query: str) -> RouteDecision:
        """Route a query without blocking the caller's asyncio event loop."""
        return await call_reasoner_async(
            self.reasoner,
            self.route,
            query,
            operation_name="route_query",
        )
