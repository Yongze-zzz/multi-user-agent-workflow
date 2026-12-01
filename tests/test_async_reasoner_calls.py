"""Regression tests for non-blocking, bounded-concurrency Reasoner calls."""

import asyncio
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from aag.reasoner.async_call import call_reasoner_async
from aag.utils.stage_tracing import bind_trace_context, get_trace_context


def _stage_payloads(caplog):
    prefix = "YIGRAPH_STAGE "
    return [
        json.loads(record.message[len(prefix):])
        for record in caplog.records
        if record.message.startswith(prefix)
    ]


def test_blocking_reasoner_call_does_not_block_event_loop():
    reasoner = SimpleNamespace()
    completion_order = []

    def blocking_call():
        time.sleep(0.08)
        completion_order.append("reasoner")
        return "done"

    async def heartbeat():
        await asyncio.sleep(0.01)
        completion_order.append("heartbeat")

    async def run():
        result, _ = await asyncio.gather(
            call_reasoner_async(reasoner, blocking_call),
            heartbeat(),
        )
        return result

    assert asyncio.run(run()) == "done"
    assert completion_order == ["heartbeat", "reasoner"]


def test_shared_reasoner_calls_are_serialized_before_thread_submission():
    reasoner = SimpleNamespace()
    counter_lock = threading.Lock()
    active = 0
    maximum_active = 0

    def blocking_call(value):
        nonlocal active, maximum_active
        with counter_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.04)
        with counter_lock:
            active -= 1
        return value

    async def run():
        return await asyncio.gather(
            call_reasoner_async(reasoner, blocking_call, "first"),
            call_reasoner_async(reasoner, blocking_call, "second"),
        )

    assert asyncio.run(run()) == ["first", "second"]
    assert maximum_active == 1


def test_reasoner_concurrency_can_match_ollama_parallelism(monkeypatch):
    monkeypatch.setenv("YIGRAPH_LLM_MAX_CONCURRENCY", "2")
    reasoner = SimpleNamespace()
    counter_lock = threading.Lock()
    active = 0
    maximum_active = 0

    def blocking_call(value):
        nonlocal active, maximum_active
        with counter_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.05)
        with counter_lock:
            active -= 1
        return value

    async def run():
        return await asyncio.gather(
            call_reasoner_async(reasoner, blocking_call, "first"),
            call_reasoner_async(reasoner, blocking_call, "second"),
        )

    assert asyncio.run(run()) == ["first", "second"]
    assert maximum_active == 2


def test_to_thread_preserves_request_trace_context_and_records_llm_queue(caplog):
    caplog.set_level(logging.INFO)
    reasoner = SimpleNamespace()

    async def run():
        with bind_trace_context(request_id="request-offload", tenant_id="tenant-2"):
            return await call_reasoner_async(
                reasoner,
                get_trace_context,
                operation_name="inspect_context",
            )

    worker_context = asyncio.run(run())
    assert worker_context["request_id"] == "request-offload"
    assert worker_context["tenant_id"] == "tenant-2"

    queue_events = [
        payload
        for payload in _stage_payloads(caplog)
        if payload.get("stage") == "llm.queue"
    ]
    assert [event["event"] for event in queue_events] == ["start", "end"]
    assert queue_events[-1]["operation"] == "inspect_context"
    assert queue_events[-1]["request_id"] == "request-offload"


def test_cancellation_keeps_shared_lock_until_sync_call_really_finishes():
    reasoner = SimpleNamespace()
    first_started = threading.Event()
    allow_first_to_finish = threading.Event()
    second_started = threading.Event()

    def blocking_call(label):
        if label == "first":
            first_started.set()
            allow_first_to_finish.wait(timeout=2)
        else:
            second_started.set()
        return label

    async def wait_until(event):
        while not event.is_set():
            await asyncio.sleep(0.001)

    async def run():
        first = asyncio.create_task(
            call_reasoner_async(reasoner, blocking_call, "first")
        )
        await wait_until(first_started)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        second = asyncio.create_task(
            call_reasoner_async(reasoner, blocking_call, "second")
        )
        await asyncio.sleep(0.02)
        assert not second_started.is_set()

        allow_first_to_finish.set()
        assert await second == "second"

    asyncio.run(run())
