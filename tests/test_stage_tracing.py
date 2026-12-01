"""Fast tests for structured request-correlated stage timing."""

import asyncio
import json
import logging
from types import SimpleNamespace

import networkx as nx

from aag.computing_engine.networkx_server.dynamic_tool_registry import (
    _create_tool_function,
)
from aag.utils.stage_tracing import (
    bind_trace_context,
    get_trace_context,
    set_trace_fields,
    stage_timer,
    trace_stage,
)


def _stage_payloads(caplog):
    prefix = "YIGRAPH_STAGE "
    return [
        json.loads(record.message[len(prefix):])
        for record in caplog.records
        if record.message.startswith(prefix)
    ]


def test_stage_timer_emits_machine_readable_correlated_records(caplog):
    logger = logging.getLogger("test.stage_tracing")
    caplog.set_level(logging.INFO)
    previous_context = get_trace_context()

    with bind_trace_context(
        request_id="request-1",
        tenant_id="user-1",
        workload="pagerank_degree_dag",
    ):
        set_trace_fields(step_id="2", algorithm="degree_centrality")
        with stage_timer(logger, "compute.tool_call", engine="networkx"):
            pass

    payloads = _stage_payloads(caplog)
    assert [payload["event"] for payload in payloads] == ["start", "end"]
    completed = payloads[-1]
    assert completed["stage"] == "compute.tool_call"
    assert completed["request_id"] == "request-1"
    assert completed["tenant_id"] == "user-1"
    assert completed["workload"] == "pagerank_degree_dag"
    assert completed["step_id"] == "2"
    assert completed["algorithm"] == "degree_centrality"
    assert completed["engine"] == "networkx"
    assert completed["wall_s"] >= 0
    assert completed["duration_ms"] >= 0
    # The context manager restores the caller's context; it does not promise
    # that an entire pytest process has never bound fields in an earlier test.
    assert get_trace_context() == previous_context


def test_trace_stage_decorator_records_failures(caplog):
    caplog.set_level(logging.INFO)

    @trace_stage("llm.test_stage")
    def fail():
        raise ValueError("expected")

    with bind_trace_context(request_id="request-2"):
        try:
            fail()
        except ValueError:
            pass

    payloads = _stage_payloads(caplog)
    assert [payload["event"] for payload in payloads] == ["start", "error"]
    assert payloads[-1]["error_type"] == "ValueError"
    assert payloads[-1]["wall_s"] >= 0


def test_networkx_tool_returns_cpu_kernel_telemetry():
    processor = SimpleNamespace(graph=nx.path_graph(3))

    def fake_scores(G):
        """Return one score per node.

        Parameters
        ----------
        G : graph
            Input graph.
        """
        return {node: float(G.degree(node)) for node in G.nodes}

    tool = _create_tool_function(
        "run_fake_scores",
        fake_scores,
        lambda: processor,
        lambda func: func,
    )
    response = json.loads(asyncio.run(tool()))

    assert response["success"] is True
    assert response["device"] == "cpu"
    assert response["cpu_kernel_wall_s"] >= 0
    assert response["cpu_kernel_process_s"] >= 0
    assert response["result"] == {"0": 1.0, "1": 2.0, "2": 1.0}
