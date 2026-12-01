"""Regression tests for robust LLM query routing."""

import asyncio
import threading

from aag.engine.router import QueryRouter, QueryType


class _FencedJsonReasoner:
    def chat(self, _messages):
        return """```json
{
  "type": "graph",
  "reason": "The request executes graph algorithms."
}
```"""


def test_router_accepts_fenced_json_from_small_local_model():
    decision = QueryRouter(_FencedJsonReasoner()).route("Run PageRank and GCN.")

    assert decision.query_type is QueryType.GRAPH
    assert decision.reason == "The request executes graph algorithms."


def test_router_accepts_compact_json_string_from_small_local_model():
    class CompactReasoner:
        def chat(self, _messages):
            return '"graph"'

    decision = QueryRouter(CompactReasoner()).route("Run PageRank.")

    assert decision.query_type is QueryType.GRAPH
    assert decision.reason == "LLM returned a compact route label."


def test_router_async_runs_blocking_chat_outside_event_loop_thread():
    event_loop_thread = threading.get_ident()

    class ThreadRecordingReasoner(_FencedJsonReasoner):
        def chat(self, messages):
            self.worker_thread = threading.get_ident()
            return super().chat(messages)

    reasoner = ThreadRecordingReasoner()
    decision = asyncio.run(QueryRouter(reasoner).route_async("Run PageRank."))

    assert decision.query_type is QueryType.GRAPH
    assert reasoner.worker_thread != event_loop_thread
