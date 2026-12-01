#!/usr/bin/env python3
"""Run YiGraph natural-language requests against a large in-memory graph.

Unlike the native microbenchmarks, this driver enters through ``AAGEngine.run``
and therefore measures routing, LLM workflow planning, scheduling, MCP transport,
graph initialization, native C++ execution, and final-answer generation.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import read_stage_events
from scripts import profile_scheduler_resources as scheduler_profiler
from scripts import monitor_benchmark_resources as resource_monitor
from scripts.workload_benchmark_common import install_execution_logging


DEFAULT_EMBED_SNAPSHOT = Path(
    "/home/hdd/yongze/yigraph-workspace/cache/llama_index/"
    "models--BAAI--bge-large-en-v1.5/snapshots/"
    "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
)
DEFAULT_AMLSIM_BANKC_ROOT = Path(
    "/home/hdd/yongze/yigraph-workspace/datasets/data/AMLSimBankC/graph"
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def user_levels(value: str) -> list[int]:
    levels = [positive_int(item.strip()) for item in value.split(",") if item.strip()]
    if not levels:
        raise argparse.ArgumentTypeError("at least one user level is required")
    return levels


class ResourceSampler:
    """Sample the benchmark tree and all Ollama processes in CPU-core units."""

    FIELDS = (
        "timestamp_ns",
        "elapsed_s",
        "phase",
        "host_cpu_percent",
        "yigraph_cpu_cores",
        "yigraph_rss_mib",
        "yigraph_processes",
        "ollama_cpu_cores",
        "ollama_rss_mib",
        "ollama_processes",
        "gpu_device_util_percent",
        "gpu_memory_used_mib",
        "yigraph_gpu_sm_percent",
        "yigraph_gpu_memory_mib",
        "ollama_gpu_sm_percent",
        "ollama_gpu_memory_mib",
        "external_gpu_sm_percent",
        "gpu_devices_json",
    )

    def __init__(self, output_path: Path, interval_s: float, gpu_index: int = 0) -> None:
        self.output_path = output_path
        self.interval_s = interval_s
        self.root = psutil.Process()
        self.started = time.monotonic()
        self.phase = "startup"
        self._phase_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._gpu_handles: list[tuple[int, Any]] = []
        self._gpu_since_us: dict[int, int] = {}
        self._gpu_smi_backend = None
        self._gpu_smi_indices: set[int] = set()
        if scheduler_profiler.nvml is not None:
            try:
                scheduler_profiler.nvml.nvmlInit()
                if gpu_index < 0:
                    gpu_indices = range(
                        scheduler_profiler.nvml.nvmlDeviceGetCount()
                    )
                else:
                    gpu_indices = (gpu_index,)
                for index in gpu_indices:
                    self._gpu_handles.append(
                        (
                            index,
                            scheduler_profiler.nvml.nvmlDeviceGetHandleByIndex(index),
                        )
                    )
                    self._gpu_since_us[index] = int(time.time() * 1_000_000)
            except Exception:
                self._gpu_handles = []
        if not self._gpu_handles:
            try:
                self._gpu_smi_backend = resource_monitor.NvidiaSmiGpuBackend()
                inventory = self._gpu_smi_backend.inventory()
                if gpu_index < 0:
                    self._gpu_smi_indices = {
                        int(device["physical_index"]) for device in inventory
                    }
                else:
                    self._gpu_smi_indices = {gpu_index}
            except Exception:
                self._gpu_smi_backend = None
                self._gpu_smi_indices = set()

    def set_phase(self, phase: str) -> None:
        with self._phase_lock:
            self.phase = phase

    @staticmethod
    def _cpu_times_by_thread(
        processes: list[psutil.Process],
    ) -> dict[tuple[int, int], float]:
        """Read live thread CPU clocks without process-level exit-time jumps."""
        totals: dict[tuple[int, int], float] = {}
        for process in processes:
            try:
                for thread in process.threads():
                    totals[(process.pid, thread.id)] = (
                        thread.user_time + thread.system_time
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        return totals

    @staticmethod
    def _cpu_delta(
        current: dict[tuple[int, int], float],
        previous: dict[tuple[int, int], float],
    ) -> float:
        # A newly discovered process/thread may already have accumulated CPU
        # time. Its first observation has no baseline and must not be charged
        # to one sampling interval. Per-thread clocks also avoid Linux process
        # totals appearing as an impossible spike when an OpenMP team joins.
        return sum(
            max(0.0, current[pid] - previous[pid])
            for pid in current.keys() & previous.keys()
        )

    @staticmethod
    def _rss(processes: list[psutil.Process]) -> int:
        total = 0
        for process in processes:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        return total

    def _groups(self) -> tuple[list[psutil.Process], list[psutil.Process]]:
        try:
            yigraph = [self.root, *self.root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            yigraph = []
        ollama: list[psutil.Process] = []
        for process in psutil.process_iter(["name"]):
            try:
                process_name = process.info.get("name") or ""
                if process_name.startswith(("ollama", "llama-server")):
                    ollama.append(process)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        return yigraph, ollama

    def start(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=max(2.0, self.interval_s * 4))
        if self._gpu_handles:
            try:
                scheduler_profiler.nvml.nvmlShutdown()
            except Exception:
                pass

    def _run(self) -> None:
        yigraph, ollama = self._groups()
        previous_yigraph_cpu = self._cpu_times_by_thread(yigraph)
        previous_ollama_cpu = self._cpu_times_by_thread(ollama)
        previous_time = time.monotonic()
        psutil.cpu_percent(interval=None)
        with self.output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDS)
            writer.writeheader()
            while not self._stop.wait(self.interval_s):
                yigraph, ollama = self._groups()
                yigraph_cpu = self._cpu_times_by_thread(yigraph)
                ollama_cpu = self._cpu_times_by_thread(ollama)
                # Record the denominator after reading the thread clocks. The
                # sampler thread can be paused for seconds while the benchmark
                # holds the GIL during million-entry JSON serialization; using
                # a timestamp captured before that pause creates impossible
                # hundreds-of-core spikes.
                sampled_at = time.monotonic()
                interval = max(sampled_at - previous_time, 1e-9)
                yigraph_cpu_delta = self._cpu_delta(
                    yigraph_cpu, previous_yigraph_cpu
                )
                ollama_cpu_delta = self._cpu_delta(ollama_cpu, previous_ollama_cpu)
                with self._phase_lock:
                    phase = self.phase
                gpu_samples = []
                for gpu_index, gpu_handle in self._gpu_handles:
                    try:
                        gpu_sample, next_since_us = scheduler_profiler.sample_gpu(
                            gpu_handle,
                            self._gpu_since_us[gpu_index],
                            {process.pid for process in yigraph},
                            {process.pid for process in ollama},
                        )
                        self._gpu_since_us[gpu_index] = next_since_us
                        gpu_sample["physical_index"] = gpu_index
                        gpu_samples.append(gpu_sample)
                    except Exception:
                        continue
                if self._gpu_smi_backend is not None:
                    try:
                        yigraph_pids = {process.pid for process in yigraph}
                        ollama_pids = {process.pid for process in ollama}
                        for raw_sample in self._gpu_smi_backend.sample():
                            physical_index = int(raw_sample["physical_index"])
                            if physical_index not in self._gpu_smi_indices:
                                continue
                            processes = raw_sample.get("compute_processes") or []
                            process_pids = {
                                int(process["pid"])
                                for process in processes
                                if process.get("pid") is not None
                            }
                            role_pids = {
                                "yigraph": process_pids & yigraph_pids,
                                "ollama": process_pids & ollama_pids,
                                "external": set(),
                            }
                            classified_pids = (
                                role_pids["yigraph"] | role_pids["ollama"]
                            )
                            for process in processes:
                                pid = int(process.get("pid") or -1)
                                if pid in classified_pids:
                                    continue
                                process_name = str(
                                    process.get("process_name") or ""
                                )
                                # The stdio MCP service can be re-parented by
                                # its launcher and disappear from psutil's
                                # descendant tree. nvidia-smi still provides
                                # its executable path, which is a stable local
                                # fallback for YiGraph/Ollama role attribution.
                                if str(PROJECT_ROOT) in process_name:
                                    role_pids["yigraph"].add(pid)
                                elif (
                                    "ollama" in process_name
                                    or "llama-server" in process_name
                                ):
                                    role_pids["ollama"].add(pid)
                                else:
                                    role_pids["external"].add(pid)
                            active_roles = {
                                role for role, pids in role_pids.items() if pids
                            }
                            device_util = float(
                                raw_sample.get("utilization_gpu_percent") or 0.0
                            )

                            def fallback_role(role: str) -> dict[str, float]:
                                pids = role_pids[role]
                                return {
                                    # nvidia-smi does not expose per-process SM
                                    # utilization. Attribute device utilization
                                    # only when process ownership is unambiguous.
                                    "sm_percent": (
                                        device_util
                                        if active_roles == {role}
                                        else 0.0
                                    ),
                                    "memory_mib": sum(
                                        float(process.get("used_memory_mib") or 0.0)
                                        for process in processes
                                        if int(process.get("pid") or -1) in pids
                                    ),
                                }

                            gpu_samples.append(
                                {
                                    "physical_index": physical_index,
                                    "device_name": raw_sample.get("name"),
                                    "device_util_percent": device_util,
                                    "device_memory_util_percent": raw_sample.get(
                                        "utilization_memory_percent"
                                    ),
                                    "device_memory_used_mib": raw_sample.get(
                                        "memory_used_mib"
                                    ),
                                    "compute_processes": processes,
                                    "utilization_source": (
                                        "nvidia-smi device utilization attributed "
                                        "only for exclusive process-role ownership"
                                    ),
                                    "active_roles": sorted(active_roles),
                                    "yigraph": fallback_role("yigraph"),
                                    "ollama": fallback_role("ollama"),
                                    "external": fallback_role("external"),
                                }
                            )
                    except Exception:
                        pass

                def role_total(role: str, metric: str) -> float:
                    return sum(
                        float((sample.get(role) or {}).get(metric) or 0.0)
                        for sample in gpu_samples
                    )

                gpu = {
                    "device_util_percent": (
                        sum(float(sample["device_util_percent"]) for sample in gpu_samples)
                        / len(gpu_samples)
                        if gpu_samples
                        else None
                    ),
                    "device_memory_used_mib": sum(
                        float(sample.get("device_memory_used_mib") or 0.0)
                        for sample in gpu_samples
                    ),
                    "yigraph": {
                        "sm_percent": role_total("yigraph", "sm_percent"),
                        "memory_mib": role_total("yigraph", "memory_mib"),
                    },
                    "ollama": {
                        "sm_percent": role_total("ollama", "sm_percent"),
                        "memory_mib": role_total("ollama", "memory_mib"),
                    },
                    "external": {
                        "sm_percent": role_total("external", "sm_percent"),
                        "memory_mib": role_total("external", "memory_mib"),
                    },
                }
                yigraph_gpu = gpu.get("yigraph") or {}
                ollama_gpu = gpu.get("ollama") or {}
                external_gpu = gpu.get("external") or {}
                writer.writerow(
                    {
                        "timestamp_ns": time.time_ns(),
                        "elapsed_s": round(sampled_at - self.started, 6),
                        "phase": phase,
                        "host_cpu_percent": psutil.cpu_percent(interval=None),
                        "yigraph_cpu_cores": round(
                            yigraph_cpu_delta / interval,
                            4,
                        ),
                        "yigraph_rss_mib": round(self._rss(yigraph) / 2**20, 3),
                        "yigraph_processes": len(yigraph),
                        "ollama_cpu_cores": round(
                            ollama_cpu_delta / interval,
                            4,
                        ),
                        "ollama_rss_mib": round(self._rss(ollama) / 2**20, 3),
                        "ollama_processes": len(ollama),
                        "gpu_device_util_percent": gpu.get("device_util_percent"),
                        "gpu_memory_used_mib": gpu.get("device_memory_used_mib"),
                        "yigraph_gpu_sm_percent": yigraph_gpu.get("sm_percent"),
                        "yigraph_gpu_memory_mib": yigraph_gpu.get("memory_mib"),
                        "ollama_gpu_sm_percent": ollama_gpu.get("sm_percent"),
                        "ollama_gpu_memory_mib": ollama_gpu.get("memory_mib"),
                        "external_gpu_sm_percent": external_gpu.get("sm_percent"),
                        "gpu_devices_json": json.dumps(
                            gpu_samples,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )
                handle.flush()
                previous_time = sampled_at
                previous_yigraph_cpu = yigraph_cpu
                previous_ollama_cpu = ollama_cpu


def build_graph(nodes: int, degree: int, seed: int):
    from aag.expert_search_engine.database.datatype import EdgeData, GraphData, VertexData

    vertices = [
        VertexData(vid=str(node), properties={"prior_sar_count": node % 2})
        for node in range(nodes)
    ]
    edges: list[EdgeData] = []
    append = edges.append
    for source in range(nodes):
        append(EdgeData(src=str(source), dst=str((source + 1) % nodes)))
        mixed = (source * 1103515245 + seed) & 0x7FFFFFFF
        for edge_index in range(1, degree):
            target = (mixed + edge_index * 2654435761) % nodes
            if target == source:
                target = (target + edge_index + 1) % nodes
            append(EdgeData(src=str(source), dst=str(target)))
    return GraphData(vertices=vertices, edges=edges)


def dataset_config(
    nodes: int,
    edges: int,
    *,
    name: str = "synthetic_native_large",
    description: str = "Large deterministic graph for YiGraph native end-to-end stress",
):
    from aag.config.data_upload_config import (
        DatasetConfig,
        EdgeSchemaConfig,
        GraphSchemaConfig,
        GraphStoreInfoConfig,
        GraphStructureConfig,
        VertexSchemaConfig,
    )

    return DatasetConfig(
        name=name,
        type="graph",
        description=description,
        schema=GraphSchemaConfig(
            vertex=[
                VertexSchemaConfig(
                    type="account",
                    path="<in-memory>",
                    format="memory",
                    query_field="account_id",
                    id_field="account_id",
                    label_field="prior_sar_count",
                    attribute_fields=["prior_sar_count"],
                )
            ],
            edge=[
                EdgeSchemaConfig(
                    type="transfer",
                    path="<in-memory>",
                    format="memory",
                    source_field="source",
                    target_field="target",
                )
            ],
            graph_structure=GraphStructureConfig(
                directed=True,
                multigraph=False,
                weighted=False,
                heterogeneous=False,
            ),
            graph_store_info=GraphStoreInfoConfig(
                backend="in_memory",
                space_name=name,
                vertex_count=nodes,
                edge_count=edges,
                status="ready",
            ),
        ),
    )


def make_query(k: int) -> str:
    return (
        "Build exactly a three-step DAG workflow over the current large directed "
        "transaction graph. Steps 1 and 2 are independent and may run in parallel. "
        "Step 1: run `betweenness_centrality` exactly once on the full graph with "
        f"`k={k}`, `normalized=True`, `weight=None`, `endpoints=False`, and "
        "`seed=42`; retain only the ten highest-scoring account IDs. Step 2: run "
        "`pagerank` exactly once on the full graph with `alpha=0.85`, "
        "`max_iter=100`, `tol=1e-6`, and `weight=None`; retain only the ten "
        "highest-scoring account IDs. Step 3 depends on both branches: report both "
        "top-ten rankings and their account-ID intersection without rerunning either "
        "graph algorithm."
    )


def validate_final_answer(result: Any) -> str:
    rendered = str(result).strip()
    if (
        not rendered
        or rendered.startswith("Unable to generate answer")
        or rendered.startswith("❌")
        or rendered.startswith("[error]")
        or rendered.startswith("[timeout]")
    ):
        raise RuntimeError("final natural-language report was empty")
    return rendered


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graph-profile",
        choices=("deterministic", "amlsim-bankc"),
        default="deterministic",
        help=(
            "deterministic preserves the v11/v12 graph; amlsim-bankc scales "
            "the local BankC account-pair degree distribution"
        ),
    )
    parser.add_argument("--nodes", type=positive_int, default=256_000)
    parser.add_argument("--degree", type=positive_int, default=8)
    parser.add_argument(
        "--amlsim-accounts",
        type=Path,
        default=DEFAULT_AMLSIM_BANKC_ROOT / "accounts.csv",
    )
    parser.add_argument(
        "--amlsim-transactions",
        type=Path,
        default=DEFAULT_AMLSIM_BANKC_ROOT / "transactions.csv",
    )
    parser.add_argument(
        "--amlsim-scale-factor",
        type=positive_int,
        default=100,
        help="number of BankC-sized account populations (BankC has 10,000 accounts)",
    )
    parser.add_argument(
        "--amlsim-degree-multiplier",
        type=positive_int,
        default=2,
        help="multiply the source unique-pair in/out degree sequence before pairing stubs",
    )
    parser.add_argument("--betweenness-k", type=positive_int, default=512)
    parser.add_argument("--users", type=user_levels, default=[1, 2, 4])
    parser.add_argument("--requests-per-user", type=positive_int, default=1)
    parser.add_argument(
        "--repetitions",
        type=positive_int,
        default=1,
        help="independent gated rounds per user-count case",
    )
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--dag-concurrency", type=positive_int, default=2)
    parser.add_argument("--threads", type=positive_int, default=8)
    parser.add_argument("--max-concurrent-native", type=positive_int, default=4)
    parser.add_argument("--max-concurrent-gpu", type=positive_int, default=1)
    parser.add_argument(
        "--mcp-cpu-workers",
        type=positive_int,
        help="CPU executor workers in the NetworkX MCP service (defaults to --max-concurrent-native)",
    )
    parser.add_argument(
        "--mcp-gpu-workers",
        type=positive_int,
        help="GPU executor workers in the NetworkX MCP service (defaults to --max-concurrent-gpu)",
    )
    parser.add_argument(
        "--llm-max-concurrency",
        type=positive_int,
        default=1,
        help="client-side concurrent calls to the shared LLM; match Ollama OLLAMA_NUM_PARALLEL",
    )
    parser.add_argument(
        "--native-mode",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--result-mode",
        choices=("full", "topk"),
        default="full",
        help="backend score-result path for validated terminal Top-K steps",
    )
    parser.add_argument("--case-label", default="unlabeled")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--ollama-port", type=positive_int, default=11436)
    parser.add_argument(
        "--ollama-context-window", type=positive_int, default=32768
    )
    parser.add_argument(
        "--ollama-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--final-answer-num-predict",
        type=positive_int,
        default=384,
        help=(
            "token budget for the final natural-language report; Qwen3 may use "
            "part of this budget for hidden thinking before emitting content"
        ),
    )
    parser.add_argument("--embed-model", type=Path, default=DEFAULT_EMBED_SNAPSHOT)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--sample-interval", type=float, default=0.25)
    parser.add_argument(
        "--gpu-index",
        type=int,
        default=-1,
        help="physical GPU index to sample, or -1 to sample all GPUs",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from aag.config.engine_config import load_config_from_yaml
    from aag.engine.aag_engine import AAGEngine
    from aag.utils.graph_conversion import flatten_graph
    from aag.utils.stage_tracing import bind_trace_context, stage_timer
    from scripts.amlsim_scaled_topology import build_scaled_amlsim_graph
    import logging

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    execution_log = install_execution_logging(output_dir / "execution.log")
    sampler = ResourceSampler(
        output_dir / "resource_samples.csv",
        args.sample_interval,
        args.gpu_index,
    )
    sampler.start()

    os.environ["YIGRAPH_NATIVE_CPU_THREADS"] = str(args.threads)
    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_OPS"] = str(
        args.max_concurrent_native
    )
    os.environ["YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS"] = str(
        args.max_concurrent_gpu
    )
    args.mcp_cpu_workers = args.mcp_cpu_workers or args.max_concurrent_native
    args.mcp_gpu_workers = args.mcp_gpu_workers or args.max_concurrent_gpu
    os.environ["YIGRAPH_MCP_CPU_EXECUTOR_WORKERS"] = str(args.mcp_cpu_workers)
    os.environ["YIGRAPH_MCP_GPU_EXECUTOR_WORKERS"] = str(args.mcp_gpu_workers)
    os.environ["YIGRAPH_LLM_MAX_CONCURRENCY"] = str(args.llm_max_concurrency)
    os.environ["YIGRAPH_NATIVE_EXECUTION"] = args.native_mode
    os.environ["YIGRAPH_NATIVE_RESULT_MODE"] = args.result_mode
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("OMP_PROC_BIND", "false")
    os.environ.setdefault("OMP_DYNAMIC", "FALSE")
    os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
    os.environ["YIGRAPH_FINAL_ANSWER_NUM_PREDICT"] = str(
        args.final_answer_num_predict
    )

    logger = logging.getLogger("yigraph.natural_language_native_stress")
    engine = None
    records: list[dict[str, Any]] = []
    graph_metadata: dict[str, Any] = {}
    experiment_started = time.perf_counter()
    try:
        config = load_config_from_yaml(str(PROJECT_ROOT / "config/engine_config.yaml"))
        config.reasoner.llm.provider = "ollama"
        config.reasoner.llm.ollama.update(
            {
                "model_name": args.model,
                "embed_model_name": str(args.embed_model.resolve()),
                "device": "cpu",
                "port": args.ollama_port,
                "timeout": args.timeout,
                "final_answer_num_predict": args.final_answer_num_predict,
                "context_window": args.ollama_context_window,
                "thinking": args.ollama_thinking,
            }
        )
        config.retrieval.embedding.update(
            {"model_name": str(args.embed_model.resolve()), "device": "cpu"}
        )
        config.retrieval.database.neo4j = {"enabled": False}

        sampler.set_phase("setup.engine")
        with bind_trace_context(
            request_id="setup",
            trace_id="setup",
            tenant_id="system",
            workload="large_graph_setup",
        ):
            with stage_timer(logger, "experiment.engine_initialize"):
                engine = AAGEngine(config)

            sampler.set_phase("setup.graph_build")
            graph_build_trace = {"graph_profile": args.graph_profile}
            if args.graph_profile == "deterministic":
                graph_build_trace.update(
                    vertex_count=args.nodes,
                    edge_count=args.nodes * args.degree,
                )
            else:
                graph_build_trace.update(
                    scale_factor=args.amlsim_scale_factor,
                    degree_multiplier=args.amlsim_degree_multiplier,
                )
            with stage_timer(
                logger,
                "experiment.graph_build",
                **graph_build_trace,
            ):
                if args.graph_profile == "amlsim-bankc":
                    graph, graph_metadata = build_scaled_amlsim_graph(
                        args.amlsim_accounts,
                        args.amlsim_transactions,
                        scale_factor=args.amlsim_scale_factor,
                        degree_multiplier=args.amlsim_degree_multiplier,
                        seed=args.seed,
                    )
                    args.nodes = len(graph.vertices)
                    args.degree = max(1, round(len(graph.edges) / args.nodes))
                    dataset_name = f"amlsim_bankc_scaled_{args.nodes}"
                    graph_config = dataset_config(
                        args.nodes,
                        len(graph.edges),
                        name=dataset_name,
                        description=(
                            "Scaled AMLSim BankC degree-distribution topology for "
                            "YiGraph native end-to-end stress"
                        ),
                    )
                else:
                    graph = build_graph(args.nodes, args.degree, args.seed)
                    graph_metadata = {
                        "profile": "deterministic",
                        "vertex_count": args.nodes,
                        "configuration_edges": len(graph.edges),
                        "seed": args.seed,
                    }
                    graph_config = dataset_config(args.nodes, len(graph.edges))
                scheduler = engine.scheduler
                scheduler.current_dataset_name = graph_config.name
                scheduler.current_dataset = [graph_config]
                scheduler.current_graph_dataset = graph_config
                scheduler.global_graph = graph
                scheduler.dataset_manager.datasets_index[graph_config.name] = {
                    "name": graph_config.name,
                    "type": "graph",
                    "data_path": graph_config.name,
                }
                scheduler.dataset_manager.graph_loader.dataset_schemas[
                    graph_config.name
                ] = [graph_config]
                graph_nodes, graph_edges = flatten_graph(graph.vertices, graph.edges)
                scheduler.data_dependency_resolver.set_global_graph(
                    graph_nodes,
                    graph_edges,
                )

            sampler.set_phase("setup.graph_preload")
            with stage_timer(
                logger,
                "experiment.graph_preload",
                vertex_count=args.nodes,
                edge_count=len(graph.edges),
            ):
                computing = scheduler.computing_engine
                computing.configure_graph_init_policy("preload-global")
                await computing.initialize(required_engines={"networkx"})
                payload = {
                    "vertices": [vertex.to_dict() for vertex in graph.vertices],
                    "edges": [edge.to_dict() for edge in graph.edges],
                    "dataset_config": graph_config.to_dict(),
                }
                initialized = await computing.ensure_graph_initialized(
                    "initialize_graph",
                    payload,
                    global_graph=graph,
                    is_global_graph=True,
                )
                if not initialized.get("success", False):
                    raise RuntimeError(f"graph preload failed: {initialized}")
                del payload

        query = make_query(args.betweenness_k)
        if args.warmup_rounds < 0:
            raise ValueError("--warmup-rounds cannot be negative")
        sampler.set_phase("warmup")
        for warmup_index in range(args.warmup_rounds):
            await asyncio.wait_for(
                engine.run(
                    query,
                    mode="normal",
                    request_id=f"native-nl-warmup-{warmup_index + 1}",
                    trace_id=f"native-nl-warmup-{warmup_index + 1}",
                    tenant_id="warmup",
                    workload="native_betweenness_pagerank_dag_warmup",
                    dag_concurrency=args.dag_concurrency,
                ),
                timeout=args.timeout,
            )

        for users in args.users:
            for repetition in range(1, args.repetitions + 1):
                phase = f"case.{users}u.rep{repetition}"
                sampler.set_phase(phase)
                gate = asyncio.Event()

                async def one_request(user_id: int) -> None:
                    await gate.wait()
                    for request_index in range(1, args.requests_per_user + 1):
                        request_id = (
                            f"native-nl-{users}u-rep{repetition}-"
                            f"u{user_id}-r{request_index}"
                        )
                        started = time.perf_counter()
                        status = "success"
                        error = None
                        result: Any = None
                        try:
                            result = await asyncio.wait_for(
                                engine.run(
                                    query,
                                    mode="normal",
                                    request_id=request_id,
                                    trace_id=request_id,
                                    tenant_id=f"user-{user_id}",
                                    workload="native_betweenness_pagerank_dag",
                                    dag_concurrency=args.dag_concurrency,
                                ),
                                timeout=args.timeout,
                            )
                            validate_final_answer(result)
                        except BaseException as exception:
                            status = "error"
                            error = f"{type(exception).__name__}: {exception}"
                        ended = time.perf_counter()
                        records.append(
                            {
                                "case_label": args.case_label,
                                "result_mode": args.result_mode,
                                "case_users": users,
                                "repetition": repetition,
                                "user_id": user_id,
                                "request_index": request_index,
                                "request_id": request_id,
                                "status": status,
                                "error": error,
                                "started_s": started - experiment_started,
                                "ended_s": ended - experiment_started,
                                "latency_s": ended - started,
                                "result_preview": str(result)[:500],
                            }
                        )

                tasks = [
                    asyncio.create_task(one_request(user))
                    for user in range(1, users + 1)
                ]
                gate.set()
                await asyncio.gather(*tasks)

        sampler.set_phase("shutdown")
    finally:
        if engine is not None:
            await engine.shutdown()
        sampler.stop()

    with (output_dir / "requests.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = list(records[0]) if records else ["request_id"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (output_dir / "requests.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    events = read_stage_events(execution_log)
    operator_metrics = [
        event
        for event in events
        if event.get("event") == "metric"
        and event.get("stage") == "compute.kernel_metrics"
    ]
    native_metrics = [
        event
        for event in operator_metrics
        if event.get("execution_backend") in {"native_cpu_openmp", "native_cuda"}
    ]
    algorithms = sorted(
        {
            str(event.get("algorithm"))
            for event in native_metrics
            if event.get("algorithm")
        }
    )
    successful = sum(record["status"] == "success" for record in records)
    actual_algorithms = set(algorithms)
    actual_backends = {
        str(event.get("execution_backend"))
        for event in native_metrics
        if event.get("execution_backend")
    }
    required_algorithms = {"run_betweenness_centrality", "run_pagerank"}
    required_backends = (
        {"native_cpu_openmp", "native_cuda"}
        if args.native_mode == "cuda"
        else {"native_cpu_openmp"}
    )
    native_backend_verified = (
        successful == len(records)
        and required_algorithms <= actual_algorithms
        and required_backends <= actual_backends
    )
    operator_metrics_by_request: dict[str, list[dict[str, Any]]] = {}
    for event in operator_metrics:
        operator_metrics_by_request.setdefault(str(event.get("request_id")), []).append(event)
    invalid_request_native_algorithms = {}
    for record in records:
        request_id = str(record["request_id"])
        request_metrics = operator_metrics_by_request.get(request_id, [])
        request_algorithms = [
            str(event.get("algorithm"))
            for event in request_metrics
            if event.get("algorithm")
        ]
        request_backends = {
            str(event.get("execution_backend"))
            for event in request_metrics
            if event.get("execution_backend")
        }
        if (
            len(request_metrics) != 2
            or set(request_algorithms) != required_algorithms
            or not required_backends <= request_backends
        ):
            invalid_request_native_algorithms[request_id] = {
                "algorithms": request_algorithms,
                "backends": sorted(request_backends),
                "operator_calls": len(request_metrics),
            }
    per_request_native_verified = not invalid_request_native_algorithms
    native_backend_verified = native_backend_verified and per_request_native_verified
    summary = {
        "configuration": {
            **vars(args),
            "output_dir": str(output_dir),
            "embed_model": str(args.embed_model),
            "query": make_query(args.betweenness_k),
            "process_cpu_affinity": sorted(os.sched_getaffinity(0)),
            "cpu_affinity_count": len(os.sched_getaffinity(0)),
        },
        "graph": graph_metadata,
        "requests": len(records),
        "successful": successful,
        "native_operator_calls": len(native_metrics),
        "native_algorithms": algorithms,
        "native_backends": sorted(actual_backends),
        "native_backend_verified": native_backend_verified,
        "per_request_native_verified": per_request_native_verified,
        "invalid_request_native_algorithms": invalid_request_native_algorithms,
        "wall_s": time.perf_counter() - experiment_started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    if not native_metrics:
        raise RuntimeError("no native operator metrics were observed")
    if successful != len(records):
        raise RuntimeError(
            f"{len(records) - successful} of {len(records)} requests failed"
        )
    if invalid_request_native_algorithms:
        raise RuntimeError(
            "per-request native operator validation failed: "
            + json.dumps(invalid_request_native_algorithms, ensure_ascii=False)
        )
    missing_algorithms = required_algorithms - actual_algorithms
    if missing_algorithms:
        raise RuntimeError(
            f"native operators were not observed: {sorted(missing_algorithms)}"
        )
    missing_backends = required_backends - actual_backends
    if missing_backends:
        raise RuntimeError(
            f"native backends were not observed: {sorted(missing_backends)}"
        )
    return summary


def main() -> None:
    args = build_parser().parse_args()
    if not args.embed_model.is_dir():
        raise SystemExit(f"embedding snapshot not found: {args.embed_model}")
    summary = asyncio.run(run(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
