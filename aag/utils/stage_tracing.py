"""Lightweight request-correlated stage timing for YiGraph.

The tracer deliberately uses the standard logging stack and ``contextvars`` so
it does not add a telemetry dependency or change execution semantics.  Each
record starts with ``YIGRAPH_STAGE`` followed by one JSON object, which keeps
the existing human-readable logs usable while making benchmark parsing
deterministic.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import logging
import time
from typing import Any, Dict, Iterator, Mapping, Optional


_TRACE_CONTEXT: contextvars.ContextVar[Dict[str, Any]] = contextvars.ContextVar(
    "yigraph_trace_context",
    default={},
)


def get_trace_context() -> Dict[str, Any]:
    """Return a copy of the trace fields bound to the current async context."""
    return dict(_TRACE_CONTEXT.get())


def set_trace_fields(**fields: Any) -> None:
    """Add or replace fields in the current trace context."""
    updated = get_trace_context()
    updated.update({key: value for key, value in fields.items() if value is not None})
    _TRACE_CONTEXT.set(updated)


@contextlib.contextmanager
def bind_trace_context(
    fields: Optional[Mapping[str, Any]] = None,
    **extra_fields: Any,
) -> Iterator[Dict[str, Any]]:
    """Temporarily bind request/step metadata to the current execution context."""
    updated = get_trace_context()
    if fields:
        updated.update({key: value for key, value in fields.items() if value is not None})
    updated.update(
        {key: value for key, value in extra_fields.items() if value is not None}
    )
    token = _TRACE_CONTEXT.set(updated)
    try:
        yield updated
    finally:
        _TRACE_CONTEXT.reset(token)


def transport_trace_context() -> Dict[str, Any]:
    """Return only JSON-safe correlation fields intended for MCP transport."""
    allowed = (
        "trace_id",
        "request_id",
        "tenant_id",
        "workload",
        "step_id",
        "algorithm",
    )
    current = get_trace_context()
    return {
        key: current[key]
        for key in allowed
        if key in current and current[key] not in (None, "")
    }


def log_stage_event(
    logger: logging.Logger,
    event: str,
    stage: str,
    **fields: Any,
) -> None:
    """Emit one structured stage event through the existing logger."""
    payload = get_trace_context()
    payload.update({key: value for key, value in fields.items() if value is not None})
    payload.update(
        {
            "event": event,
            "stage": stage,
            "timestamp_ns": time.time_ns(),
        }
    )
    logger.info(
        "YIGRAPH_STAGE %s",
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str),
    )


@contextlib.contextmanager
def stage_timer(
    logger: logging.Logger,
    stage: str,
    **fields: Any,
) -> Iterator[None]:
    """Log start/end/error records and elapsed wall time for one stage."""
    started = time.perf_counter()
    log_stage_event(logger, "start", stage, **fields)
    try:
        yield
    except BaseException as exc:
        elapsed_s = time.perf_counter() - started
        log_stage_event(
            logger,
            "error",
            stage,
            wall_s=round(elapsed_s, 6),
            duration_ms=round(elapsed_s * 1000.0, 3),
            error_type=type(exc).__name__,
            error=str(exc),
            **fields,
        )
        raise
    else:
        elapsed_s = time.perf_counter() - started
        log_stage_event(
            logger,
            "end",
            stage,
            wall_s=round(elapsed_s, 6),
            duration_ms=round(elapsed_s * 1000.0, 3),
            **fields,
        )


def trace_stage(stage: str, **static_fields: Any):
    """Decorator form of :func:`stage_timer` for sync and async boundaries."""
    def decorator(func):
        logger = logging.getLogger(func.__module__)
        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                with stage_timer(logger, stage, **static_fields):
                    return await func(*args, **kwargs)

            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            with stage_timer(logger, stage, **static_fields):
                return func(*args, **kwargs)

        return sync_wrapper

    return decorator
