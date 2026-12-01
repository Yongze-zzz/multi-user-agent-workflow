import asyncio
import inspect
import json
import os
import shutil
import threading
import time
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from aag.computing_engine.native.backend import (
    NativeExecutionResult,
    NativeGraphExecutor,
    CSRGraph,
    execute_native_algorithm,
)
from aag.computing_engine.networkx_server.dynamic_tool_registry import (
    _create_tool_function,
)


pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None,
    reason="native CPU graph operator tests require g++",
)


@pytest.fixture()
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("YIGRAPH_NATIVE_CPU_THREADS", "2")
    return NativeGraphExecutor(cache_dir=tmp_path)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("endpoints", [False, True])
def test_openmp_betweenness_matches_networkx(
    executor,
    directed,
    normalized,
    endpoints,
):
    graph = nx.gnp_random_graph(32, 0.14, seed=7, directed=directed)
    parameters = {
        "k": 13,
        "normalized": normalized,
        "weight": None,
        "endpoints": endpoints,
        "seed": 19,
    }

    expected = nx.betweenness_centrality(graph, **parameters)
    actual = executor.betweenness_centrality(graph, **parameters)

    assert actual.metrics["execution_backend"] == "native_cpu_openmp"
    assert actual.metrics["native_threads"] == 2
    assert actual.value == pytest.approx(expected, abs=1.0e-12)


def test_native_graph_conversion_is_cached(executor):
    graph = nx.path_graph(20)

    first = executor.betweenness_centrality(graph, k=8, seed=3)
    second = executor.betweenness_centrality(graph, k=8, seed=3)

    assert first.metrics["native_graph_cache_hit"] is False
    assert second.metrics["native_graph_cache_hit"] is True
    assert second.metrics["native_graph_conversion_wall_s"] == 0.0


def test_immutable_graph_cache_skips_expensive_shape_scan(executor, monkeypatch):
    graph = nx.path_graph(20)
    monkeypatch.setenv("YIGRAPH_NATIVE_ASSUME_IMMUTABLE_GRAPH", "1")
    executor.betweenness_centrality(graph, k=8, seed=3)

    def fail_if_scanned():
        raise AssertionError("immutable cache hit must not rescan all degrees")

    monkeypatch.setattr(graph, "number_of_edges", fail_if_scanned)
    cached = executor.betweenness_centrality(graph, k=8, seed=3)
    assert cached.metrics["native_graph_cache_hit"] is True


@pytest.mark.parametrize("algorithm", ["betweenness", "pagerank"])
def test_native_topk_matches_full_stable_sort(executor, algorithm):
    graph = nx.gnp_random_graph(48, 0.12, seed=17, directed=True)
    if algorithm == "betweenness":
        full = executor.betweenness_centrality(graph, k=19, seed=23)
        compact = executor.betweenness_centrality(
            graph, k=19, seed=23, result_mode="topk", top_k=10
        )
    else:
        full = executor.pagerank(graph)
        compact = executor.pagerank(graph, result_mode="topk", top_k=10)

    expected = dict(
        list(sorted(full.value.items(), key=lambda item: item[1], reverse=True))[:10]
    )
    assert list(compact.value) == list(expected)
    assert compact.value == pytest.approx(expected, abs=1.0e-12)
    assert compact.metrics["native_result_mode_effective"] == "topk"
    assert compact.metrics["native_returned_items"] == 10
    assert compact.metrics["native_graph_algorithm_call_count"] == 1
    assert compact.metrics["native_topk_operation_count"] == 1


@pytest.mark.parametrize(
    ("top_k", "expected_indices"),
    [
        (0, []),
        (2, [1, 2]),
        (3, [1, 2, 3]),
        (99, [1, 2, 3, 0]),
    ],
)
def test_native_topk_boundaries_ties_and_infinity(
    executor, top_k, expected_indices
):
    graph = nx.path_graph(4, create_using=nx.DiGraph)
    csr = CSRGraph.from_networkx(graph)
    scores = np.asarray([1.0, float("inf"), 3.0, 3.0], dtype=np.float64)

    value, metrics = executor._materialize_scores(
        csr, scores, result_mode="topk", top_k=top_k
    )

    assert list(value) == expected_indices
    assert metrics["native_returned_items"] == min(top_k, 4)


def test_native_topk_nan_preserves_full_legacy_path(executor):
    csr = CSRGraph.from_networkx(nx.path_graph(3, create_using=nx.DiGraph))
    scores = np.asarray([1.0, float("nan"), 2.0], dtype=np.float64)

    value, metrics = executor._materialize_scores(
        csr, scores, result_mode="topk", top_k=2
    )

    assert list(value) == [0, 1, 2]
    assert metrics["native_result_mode_effective"] == "full"
    assert metrics["native_result_fallback_reason"].startswith("nan_")


def test_openmp_pagerank_matches_networkx(executor):
    graph = nx.gnp_random_graph(80, 0.08, seed=11, directed=True)

    expected = nx.pagerank(
        graph,
        alpha=0.9,
        max_iter=200,
        tol=1.0e-10,
        weight=None,
    )
    actual = executor.pagerank(
        graph,
        alpha=0.9,
        max_iter=200,
        tol=1.0e-10,
    )

    assert actual.value == pytest.approx(expected, abs=1.0e-12)
    assert actual.metrics["native_iterations"] > 0


def test_dispatcher_falls_back_for_weighted_algorithms(monkeypatch):
    monkeypatch.setenv("YIGRAPH_NATIVE_EXECUTION", "auto")
    graph = nx.path_graph(5)
    nx.set_edge_attributes(graph, 2.0, "cost")

    assert execute_native_algorithm(
        "betweenness_centrality",
        graph,
        {"weight": "cost"},
    ) is None
    assert execute_native_algorithm(
        "pagerank",
        graph,
        {"weight": "cost"},
    ) is None


def test_pagerank_default_unit_weights_use_native_dispatch(monkeypatch, tmp_path):
    monkeypatch.setenv("YIGRAPH_NATIVE_EXECUTION", "cpu")
    monkeypatch.setenv("YIGRAPH_NATIVE_CPU_THREADS", "2")
    graph = nx.path_graph(12, create_using=nx.DiGraph)
    monkeypatch.setattr(
        "aag.computing_engine.native.backend._DEFAULT_EXECUTOR",
        NativeGraphExecutor(cache_dir=tmp_path),
    )

    actual = execute_native_algorithm("pagerank", graph, {})

    assert actual is not None
    expected = nx.pagerank(graph)
    assert actual.value == pytest.approx(expected, abs=1.0e-12)


def test_dispatcher_can_be_disabled(monkeypatch):
    monkeypatch.setenv("YIGRAPH_NATIVE_EXECUTION", "off")

    assert execute_native_algorithm(
        "betweenness_centrality",
        nx.path_graph(5),
        {"weight": None},
    ) is None


def test_dynamic_networkx_tool_returns_native_placement_metrics(monkeypatch):
    native_result = NativeExecutionResult(
        value={"A": 0.25},
        metrics={
            "execution_backend": "native_cpu_openmp",
            "native_operator": "betweenness_centrality_unweighted",
            "native_threads": 4,
            "native_admission_wait_s": 0.01,
        },
    )
    monkeypatch.setattr(
        "aag.computing_engine.networkx_server.dynamic_tool_registry.execute_native_algorithm",
        lambda *_args, **_kwargs: native_result,
    )
    processor = SimpleNamespace(graph=nx.path_graph(["A", "B", "C"]))
    wrapper = _create_tool_function(
        "run_betweenness_centrality",
        nx.betweenness_centrality,
        lambda: processor,
        lambda function: function,
    )

    payload = json.loads(asyncio.run(wrapper(k=2, seed=7, weight=None)))

    assert payload["success"] is True
    assert payload["result"] == {"A": 0.25}
    assert payload["execution_backend"] == "native_cpu_openmp"
    assert payload["native_threads"] == 4
    assert payload["worker_pid"] == os.getpid()
    assert payload["mcp_executor_resource"] == "cpu"


def test_dynamic_networkx_tool_forwards_internal_topk_request(monkeypatch):
    captured = {}

    def fake_execute(_algorithm, _graph, parameters):
        captured.update(parameters)
        return NativeExecutionResult(
            value={"B": 0.5},
            metrics={
                "execution_backend": "native_cpu_openmp",
                "native_result_mode_requested": "topk",
            },
        )

    monkeypatch.setattr(
        "aag.computing_engine.networkx_server.dynamic_tool_registry.execute_native_algorithm",
        fake_execute,
    )
    processor = SimpleNamespace(graph=nx.path_graph(["A", "B", "C"]))
    wrapper = _create_tool_function(
        "run_betweenness_centrality",
        nx.betweenness_centrality,
        lambda: processor,
        lambda function: function,
    )

    payload = json.loads(
        asyncio.run(
            wrapper(
                k=2,
                seed=7,
                weight=None,
                yigraph_result_mode="topk",
                yigraph_top_k=1,
            )
        )
    )

    assert "yigraph_result_mode" in inspect.signature(wrapper).parameters
    assert captured["yigraph_result_mode"] == "topk"
    assert captured["yigraph_top_k"] == 1
    assert payload["result"] == {"B": 0.5}


def test_mcp_cpu_and_gpu_executor_lanes_overlap(monkeypatch):
    monkeypatch.setenv("YIGRAPH_NATIVE_EXECUTION", "cuda")
    monkeypatch.setenv("YIGRAPH_MCP_CPU_EXECUTOR_WORKERS", "1")
    monkeypatch.setenv("YIGRAPH_MCP_GPU_EXECUTOR_WORKERS", "1")
    active: set[str] = set()
    active_lock = threading.Lock()
    overlapped = threading.Event()

    def fake_execute(algorithm, _graph, _parameters):
        with active_lock:
            active.add(algorithm)
            if active == {"betweenness_centrality", "pagerank"}:
                overlapped.set()
        time.sleep(0.08)
        with active_lock:
            active.remove(algorithm)
        backend = "native_cuda" if algorithm == "pagerank" else "native_cpu_openmp"
        return NativeExecutionResult(
            value={0: 0.5},
            metrics={"execution_backend": backend},
        )

    monkeypatch.setattr(
        "aag.computing_engine.networkx_server.dynamic_tool_registry.execute_native_algorithm",
        fake_execute,
    )
    processor = SimpleNamespace(graph=nx.path_graph(5, create_using=nx.DiGraph))
    cpu_tool = _create_tool_function(
        "run_betweenness_centrality",
        nx.betweenness_centrality,
        lambda: processor,
        lambda function: function,
    )
    gpu_tool = _create_tool_function(
        "run_pagerank",
        nx.pagerank,
        lambda: processor,
        lambda function: function,
    )

    async def run():
        return await asyncio.gather(
            cpu_tool(k=2, seed=7, weight=None, yigraph_device="cpu"),
            gpu_tool(weight=None, yigraph_device="cuda"),
        )

    cpu_response, gpu_response = map(json.loads, asyncio.run(run()))

    assert overlapped.is_set()
    assert cpu_response["mcp_executor_resource"] == "cpu"
    assert gpu_response["mcp_executor_resource"] == "gpu"
    assert cpu_response["device"] == "cpu"
    assert gpu_response["device"] == "cuda"
    assert cpu_response["mcp_executor_limit"] == 1
    assert gpu_response["mcp_executor_limit"] == 1
