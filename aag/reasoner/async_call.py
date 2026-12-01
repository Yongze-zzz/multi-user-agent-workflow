"""Async bridge for YiGraph's synchronous Reasoner providers.

The current Ollama and OpenAI environments expose blocking methods.  Calling
them directly from Scheduler coroutines blocks the sole asyncio event-loop and
prevents other tenants from even entering the request pipeline.  This module
offloads those calls while preserving the existing synchronous provider API.

A bounded semaphore is kept per Reasoner and event loop.  YiGraph request
schedulers share the same Reasoner instance, so the semaphore both protects
the shared LlamaIndex / OpenAI client and permits a deliberately configured
number of concurrent provider calls.  Admission is acquired *before*
submitting work to the executor so queued tenants do not consume all executor
workers while waiting.
"""

from __future__ import annotations

import asyncio
import atexit
import contextvars
import functools
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, TypeVar

from aag.utils.stage_tracing import log_stage_event, stage_timer


logger = logging.getLogger(__name__)
T = TypeVar("T")

_SEMAPHORES_ATTRIBUTE = "_yigraph_async_reasoner_semaphores"
_EXECUTOR_LOCK = threading.Lock()
_EXECUTORS: Dict[int, ThreadPoolExecutor] = {}
_UTILITY_EXECUTOR: ThreadPoolExecutor | None = None


def _reasoner_executor(limit: int) -> ThreadPoolExecutor:
    """Return YiGraph's managed provider pool.

    Python 3.13 builds used by the experiment host can stall for minutes in
    ``asyncio.run``'s default-executor shutdown after ``asyncio.to_thread``.
    A process-owned pool also makes the worker budget explicit and reusable.
    """
    with _EXECUTOR_LOCK:
        executor = _EXECUTORS.get(limit)
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=limit,
                thread_name_prefix="yigraph-llm",
            )
            _EXECUTORS[limit] = executor
        return executor


def _utility_executor() -> ThreadPoolExecutor:
    global _UTILITY_EXECUTOR
    limit = _positive_utility_limit()
    with _EXECUTOR_LOCK:
        if _UTILITY_EXECUTOR is None:
            _UTILITY_EXECUTOR = ThreadPoolExecutor(
                max_workers=limit,
                thread_name_prefix="yigraph-utility",
            )
        return _UTILITY_EXECUTOR


def _positive_utility_limit() -> int:
    value = int(os.getenv("YIGRAPH_UTILITY_EXECUTOR_WORKERS", "4"))
    if value <= 0:
        raise ValueError("YIGRAPH_UTILITY_EXECUTOR_WORKERS must be positive")
    return value


async def _await_concurrent_future(future) -> Any:
    while not future.done():
        await asyncio.sleep(0.001)
    return future.result()


async def call_blocking_async(operation: Callable[..., T], /, *args, **kwargs) -> T:
    """Run non-LLM blocking utility work without the LLM admission gate."""
    context = contextvars.copy_context()
    invocation = functools.partial(operation, *args, **kwargs)
    return await _await_concurrent_future(
        _utility_executor().submit(context.run, invocation)
    )


def shutdown_reasoner_executors() -> None:
    global _UTILITY_EXECUTOR
    with _EXECUTOR_LOCK:
        executors = list(_EXECUTORS.values())
        _EXECUTORS.clear()
        if _UTILITY_EXECUTOR is not None:
            executors.append(_UTILITY_EXECUTOR)
            _UTILITY_EXECUTOR = None
    for executor in executors:
        executor.shutdown(wait=True, cancel_futures=False)


atexit.register(shutdown_reasoner_executors)


def _reasoner_concurrency_limit() -> int:
    raw = os.getenv("YIGRAPH_LLM_MAX_CONCURRENCY", "1").strip()
    try:
        limit = int(raw)
    except ValueError as exception:
        raise ValueError(
            "YIGRAPH_LLM_MAX_CONCURRENCY must be a positive integer"
        ) from exception
    if limit <= 0:
        raise ValueError("YIGRAPH_LLM_MAX_CONCURRENCY must be positive")
    return limit


def _get_reasoner_semaphore(reasoner: Any) -> asyncio.Semaphore:
    """Return the bounded admission gate for the current event loop."""
    loop = asyncio.get_running_loop()
    semaphores: Dict[
        asyncio.AbstractEventLoop,
        tuple[int, asyncio.Semaphore],
    ] | None = getattr(
        reasoner,
        _SEMAPHORES_ATTRIBUTE,
        None,
    )
    if semaphores is None:
        semaphores = {}
        setattr(reasoner, _SEMAPHORES_ATTRIBUTE, semaphores)

    limit = _reasoner_concurrency_limit()
    cached = semaphores.get(loop)
    if cached is None or cached[0] != limit:
        cached = (limit, asyncio.Semaphore(limit))
        semaphores[loop] = cached
    return cached[1]


async def call_reasoner_async(
    reasoner: Any,
    operation: Callable[..., T],
    /,
    *args: Any,
    operation_name: str | None = None,
    **kwargs: Any,
) -> T:
    """Run one blocking Reasoner operation without blocking the event loop.

    The managed executor receives an explicit ``contextvars`` copy, retaining
    YiGraph request/tenant trace fields in the worker. Calls are bounded per
    shared Reasoner by ``YIGRAPH_LLM_MAX_CONCURRENCY`` (default 1).
    ``llm.queue`` measures only time waiting to enter that shared client.
    """
    name = operation_name or getattr(operation, "__name__", type(operation).__name__)
    semaphore = _get_reasoner_semaphore(reasoner)

    slot_requested_ns = time.time_ns()
    with stage_timer(logger, "llm.queue", operation=name):
        await semaphore.acquire()
    slot_acquired_ns = time.time_ns()
    log_stage_event(
        logger,
        "acquired",
        "llm.slot",
        operation=name,
        slot_requested_ns=slot_requested_ns,
        slot_acquired_ns=slot_acquired_ns,
        slot_queue_wait_s=(slot_acquired_ns - slot_requested_ns) / 1e9,
        concurrency_limit=_reasoner_concurrency_limit(),
    )
    async def run_and_release() -> T:
        try:
            # Ollama exposes request admission but not its CUDA streams.  The
            # sharing coordinator therefore brackets the real provider call at
            # request granularity and only activates when graph and LLM are
            # configured on the same physical GPU.
            from aag.scheduling import get_gpu_sharing_coordinator

            coordinator = get_gpu_sharing_coordinator()
            async with coordinator.admit(
                owner=f"llm:{name}",
                activity_class="device_intensive",
            ):
                context = contextvars.copy_context()
                def invoke_provider() -> T:
                    with stage_timer(
                        logger,
                        "llm.provider",
                        operation=name,
                        worker_tid=threading.get_native_id(),
                    ):
                        return operation(*args, **kwargs)

                future = _reasoner_executor(
                    _reasoner_concurrency_limit()
                ).submit(
                    context.run,
                    invoke_provider,
                )
                # Polling is intentional on the experiment host: its Python
                # 3.13 build can lose the selector wakeup posted by a worker's
                # ``call_soon_threadsafe``. A 1 ms timer keeps completion
                # deterministic without blocking the event loop.
                return await _await_concurrent_future(future)
        finally:
            # Release before this task becomes done.  A done callback can run a
            # loop turn after a shielded awaiter resumes, allowing an immediate
            # follow-up call to wait forever on some Python/event-loop versions.
            semaphore.release()
            log_stage_event(
                logger,
                "released",
                "llm.slot",
                operation=name,
                slot_requested_ns=slot_requested_ns,
                slot_acquired_ns=slot_acquired_ns,
                slot_released_ns=time.time_ns(),
                concurrency_limit=_reasoner_concurrency_limit(),
            )

    try:
        worker = asyncio.create_task(run_and_release())
    except BaseException:
        semaphore.release()
        raise

    # Shield the worker so cancelling an HTTP request does not cancel the
    # asyncio wrapper and prematurely release client admission while the
    # underlying synchronous provider call is still running.
    return await asyncio.shield(worker)
