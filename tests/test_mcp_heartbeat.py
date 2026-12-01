from __future__ import annotations

import asyncio

from aag.computing_engine.mcp_client import _await_mcp_with_heartbeat


def test_mcp_heartbeat_returns_async_result() -> None:
    async def scenario() -> None:
        async def operation() -> str:
            await asyncio.sleep(0.005)
            return "done"

        assert await _await_mcp_with_heartbeat(operation()) == "done"

    asyncio.run(scenario())


def test_mcp_heartbeat_propagates_cancellation() -> None:
    async def scenario() -> None:
        cancelled = asyncio.Event()

        async def operation() -> None:
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        waiter = asyncio.create_task(_await_mcp_with_heartbeat(operation()))
        await asyncio.sleep(0.005)
        waiter.cancel()
        try:
            await waiter
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("heartbeat waiter was not cancelled")
        assert cancelled.is_set()

    asyncio.run(scenario())
