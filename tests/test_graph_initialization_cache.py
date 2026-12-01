"""Tests for opt-in immutable-global MCP graph reuse."""

import asyncio
from types import SimpleNamespace

import aag.computing_engine.computing_engine as computing_engine_module
from aag.computing_engine.computing_engine import ComputingEngine
from aag.expert_search_engine.database.datatype import GraphData


def _engine(policy: str = "preload-global") -> ComputingEngine:
    engine = ComputingEngine()
    engine.configure_graph_init_policy(policy)
    return engine


def test_preload_global_reuses_same_graph_per_engine():
    engine = _engine()
    graph = GraphData(vertices=[], edges=[])
    calls = []

    async def run_algorithm(algorithm, payload):
        calls.append((algorithm, payload))
        return {"success": True}

    engine.run_algorithm = run_algorithm

    async def run():
        first = await engine.ensure_graph_initialized(
            "initialize_graph", {}, global_graph=graph, is_global_graph=True
        )
        second = await engine.ensure_graph_initialized(
            "initialize_graph", {}, global_graph=graph, is_global_graph=True
        )
        return first, second

    first, second = asyncio.run(run())

    assert first.get("cached") is not True
    assert second["cached"] is True
    assert [algorithm for algorithm, _ in calls] == ["initialize_graph"]


def test_preload_global_partitions_networkx_and_pyg_caches():
    engine = _engine()
    graph = GraphData(vertices=[], edges=[])
    calls = []

    async def run_algorithm(algorithm, payload):
        calls.append(algorithm)
        return {"success": True}

    engine.run_algorithm = run_algorithm

    async def run():
        for algorithm in ("initialize_graph", "initialize_graph_pyg"):
            await engine.ensure_graph_initialized(
                algorithm, {}, global_graph=graph, is_global_graph=True
            )
            await engine.ensure_graph_initialized(
                algorithm, {}, global_graph=graph, is_global_graph=True
            )

    asyncio.run(run())

    assert calls == ["initialize_graph", "initialize_graph_pyg"]


def test_preload_global_does_not_collide_for_equal_size_graph_objects():
    engine = _engine()
    first_graph = GraphData(vertices=[], edges=[])
    second_graph = GraphData(vertices=[], edges=[])
    calls = []

    async def run_algorithm(algorithm, payload):
        calls.append(payload)
        return {"success": True}

    engine.run_algorithm = run_algorithm

    async def run():
        await engine.ensure_graph_initialized(
            "initialize_graph", {"graph": "first"},
            global_graph=first_graph, is_global_graph=True
        )
        await engine.ensure_graph_initialized(
            "initialize_graph", {"graph": "second"},
            global_graph=second_graph, is_global_graph=True
        )

    asyncio.run(run())

    assert calls == [{"graph": "first"}, {"graph": "second"}]


def test_preload_global_cache_probe_allows_payload_to_be_omitted_on_hit():
    engine = _engine()
    graph = GraphData(vertices=[], edges=[])
    calls = 0

    async def run_algorithm(algorithm, payload):
        nonlocal calls
        calls += 1
        return {"success": True}

    engine.run_algorithm = run_algorithm

    async def run():
        await engine.ensure_graph_initialized(
            "initialize_graph", {}, global_graph=graph, is_global_graph=True
        )
        assert engine.is_global_graph_initialized("initialize_graph", graph)
        return await engine.ensure_graph_initialized(
            "initialize_graph", None, global_graph=graph, is_global_graph=True
        )

    result = asyncio.run(run())

    assert result["cached"] is True
    assert calls == 1


def test_preload_global_coalesces_concurrent_cache_misses():
    engine = _engine()
    graph = GraphData(vertices=[], edges=[])
    calls = 0

    async def run_algorithm(algorithm, payload):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return {"success": True}

    engine.run_algorithm = run_algorithm

    async def run():
        await asyncio.gather(
            *[
                engine.ensure_graph_initialized(
                    "initialize_graph",
                    {},
                    global_graph=graph,
                    is_global_graph=True,
                )
                for _ in range(8)
            ]
        )

    asyncio.run(run())

    assert calls == 1


def test_preload_global_does_not_cache_failed_initialization():
    engine = _engine()
    graph = GraphData(vertices=[], edges=[])
    outcomes = iter((False, True))
    calls = 0

    async def run_algorithm(algorithm, payload):
        nonlocal calls
        calls += 1
        return {"success": next(outcomes)}

    engine.run_algorithm = run_algorithm

    async def run():
        first = await engine.ensure_graph_initialized(
            "initialize_graph", {}, global_graph=graph, is_global_graph=True
        )
        second = await engine.ensure_graph_initialized(
            "initialize_graph", {}, global_graph=graph, is_global_graph=True
        )
        return first, second

    first, second = asyncio.run(run())

    assert first["success"] is False
    assert second["success"] is True
    assert calls == 2


def test_preload_global_rejects_subgraphs_instead_of_reusing_wrong_state():
    engine = _engine()
    graph = GraphData(vertices=[], edges=[])

    async def run_algorithm(algorithm, payload):
        raise AssertionError("subgraph initialization must be rejected before MCP")

    engine.run_algorithm = run_algorithm

    async def run():
        try:
            await engine.ensure_graph_initialized(
                "initialize_graph", {}, global_graph=graph, is_global_graph=False
            )
        except RuntimeError as exc:
            return str(exc)
        raise AssertionError("expected RuntimeError")

    message = asyncio.run(run())
    assert "only supports the immutable global graph" in message


def test_per_step_policy_preserves_original_initialization_semantics():
    engine = _engine("per-step")
    graph = GraphData(vertices=[], edges=[])
    calls = 0

    async def run_algorithm(algorithm, payload):
        nonlocal calls
        calls += 1
        return {"success": True}

    engine.run_algorithm = run_algorithm

    async def run():
        for _ in range(2):
            await engine.ensure_graph_initialized(
                "initialize_graph", {}, global_graph=graph, is_global_graph=True
            )

    asyncio.run(run())
    assert calls == 2


def test_initialize_can_skip_unneeded_mcp_engines(monkeypatch):
    engine = ComputingEngine()
    connected = []

    class FakeClient:
        def __init__(self, *, server_command, server_args):
            self.server_args = server_args

        async def connect(self):
            connected.append(tuple(self.server_args))
            return True

    monkeypatch.setattr(computing_engine_module, "GraphMCPClient", FakeClient)
    monkeypatch.setattr(
        computing_engine_module.importlib,
        "import_module",
        lambda _path: SimpleNamespace(),
    )
    monkeypatch.setattr(
        engine,
        "_load_config",
        lambda: {
            "engine_supported_algorithms": {},
            "servers": {
                "networkx": {"command": "python", "args": ["networkx-server"]},
                "pyg": {"command": "python", "args": ["pyg-server"]},
            },
        },
    )

    asyncio.run(engine.initialize(required_engines={"networkx"}))

    assert set(engine.clients) == {"networkx"}
    assert connected == [("networkx-server",)]
