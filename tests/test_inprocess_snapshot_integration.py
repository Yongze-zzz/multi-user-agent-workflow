from __future__ import annotations

import asyncio
import json

import numpy as np

from aag.computing_engine.inprocess_client import InProcessNetworkXClient
from scripts.run_natural_language_native_stress import dataset_config


def test_snapshot_and_native_operator_through_inprocess_tool_contract(
    tmp_path,
    monkeypatch,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    np.save(
        snapshot / "sources.npy",
        np.asarray([0, 1, 2], dtype=np.int64),
        allow_pickle=False,
    )
    np.save(
        snapshot / "targets.npy",
        np.asarray([1, 2, 0], dtype=np.int64),
        allow_pickle=False,
    )
    (snapshot / "manifest.json").write_text(
        json.dumps(
            {
                "format": "yigraph-indexed-edge-snapshot-v1",
                "vertex_count": 3,
                "edge_count": 3,
                "directed": True,
                "multiedge": False,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("YIGRAPH_GRAPH_SNAPSHOT_ROOT", str(tmp_path))
    monkeypatch.setenv("YIGRAPH_NATIVE_EXECUTION", "auto")
    monkeypatch.setenv("YIGRAPH_NATIVE_CPU_THREADS", "2")
    monkeypatch.setenv("YIGRAPH_NATIVE_MAX_CONCURRENT_OPS", "1")
    monkeypatch.setenv("YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS", "1")

    async def scenario() -> None:
        client = InProcessNetworkXClient()
        assert await client.connect()
        try:
            initialized = await asyncio.wait_for(
                client.call_tool(
                    "run_initialize_graph_from_snapshot",
                    {
                        "snapshot_dir": str(snapshot),
                        "dataset_config": dataset_config(
                            3,
                            3,
                            name="snapshot_integration",
                        ).to_dict(),
                    },
                ),
                timeout=20.0,
            )
            assert initialized["success"] is True
            assert initialized["result"]["节点数"] == 3
            assert initialized["result"]["边数"] == 3

            result = await asyncio.wait_for(
                client.call_tool(
                    "run_pagerank",
                    {
                        "alpha": 0.85,
                        "max_iter": 100,
                        "tol": 1e-6,
                        "weight": None,
                        "yigraph_device": "cpu",
                        "yigraph_result_mode": "topk",
                        "yigraph_top_k": 3,
                    },
                ),
                timeout=20.0,
            )
            assert result["success"] is True
            assert result["execution_transport"] == "in_process"
            assert result["execution_backend"] == "native_cpu_openmp"
            assert list(result["result"]) == ["0", "1", "2"]
        finally:
            await client.disconnect()

    asyncio.run(scenario())
