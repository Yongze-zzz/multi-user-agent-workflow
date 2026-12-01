#!/usr/bin/env python3
"""Exercise the third-round Agentic decision through the real Reasoner facade."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aag.config.engine_config import load_config_from_yaml
from aag.reasoner.model_deployment import Reasoner
from aag.scheduling.heterogeneous import AgenticDeviceScheduler


async def main() -> None:
    os.environ["YIGRAPH_HETERO_SCHEDULER"] = "agentic"
    os.environ["YIGRAPH_LLM_MAX_CONCURRENCY"] = "2"
    config = load_config_from_yaml("config/engine_config.yaml")
    config.reasoner.llm.provider = "ollama"
    config.reasoner.llm.ollama.update(
        {
            "model_name": "qwen3:4b",
            "embed_model_name": str(
                Path(
                    "/home/hdd/yongze/yigraph-workspace/cache/llama_index/"
                    "models--BAAI--bge-large-en-v1.5/snapshots/"
                    "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
                )
            ),
            "device": "cpu",
            "port": int(os.getenv("YIGRAPH_PAIRED_OLLAMA_PORT", "11439")),
            "thinking": False,
            "context_window": 32768,
        }
    )
    reasoner = Reasoner(config.reasoner)
    scheduler = AgenticDeviceScheduler()
    first = await scheduler.choose("pagerank", "auto", reasoner=reasoner)
    scheduler.observe(
        "pagerank", first,
        {"device": "cpu", "native_service_wall_s": 0.02},
        call_wall_s=0.02,
    )
    second = await scheduler.choose("pagerank", "auto", reasoner=reasoner)
    scheduler.observe(
        "pagerank", second,
        {
            "device": "cuda:0",
            "native_service_wall_s": 0.03,
            "gpu_graph_h2d_ms": 10.0,
            "gpu_kernel_ms": 4.0,
            "gpu_result_d2h_ms": 1.0,
        },
        call_wall_s=0.03,
    )
    decision = await scheduler.choose("pagerank", "auto", reasoner=reasoner)
    if decision.source not in {"scheduler_llm", "online_monitor_fallback"}:
        raise RuntimeError(f"unexpected third-round source: {decision.source}")
    print(decision)


if __name__ == "__main__":
    asyncio.run(main())
