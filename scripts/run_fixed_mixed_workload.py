#!/usr/bin/env python3
"""Run fixed-ratio CPU, GPU, and hybrid DAG workloads across user levels."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if __package__:
    from .workload_benchmark_common import (
        BenchmarkEngineSession,
        WorkloadSpec,
        cpu_triple_centrality_workload,
        fixed_mixed_plan,
        heavy_betweenness_gat_workload,
        install_execution_logging,
        run_benchmark,
        stress_cpu_gpu_workload,
        write_summary_csv,
    )
else:
    from workload_benchmark_common import (
        BenchmarkEngineSession,
        WorkloadSpec,
        cpu_triple_centrality_workload,
        fixed_mixed_plan,
        heavy_betweenness_gat_workload,
        install_execution_logging,
        run_benchmark,
        stress_cpu_gpu_workload,
        write_summary_csv,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("yigraph.fixed_mixed_benchmark")


CPU_DAG_WORKLOADS = (
    WorkloadSpec(
        name="pagerank_degree_dag",
        weight=1,
        query=(
            "Build a three-step DAG workflow over the current transaction graph. "
            "Steps 1 and 2 are independent. Step 1: run `pagerank` exactly once "
            "and retain its ten highest-scoring accounts. Step 2: run "
            "`degree_centrality` exactly once and retain its ten highest-scoring "
            "accounts. Step 3 depends on both branches: report both rankings and "
            "their account-ID intersection without rerunning either algorithm."
        ),
    ),
    WorkloadSpec(
        name="betweenness_closeness_dag",
        weight=1,
        query=(
            "Build a three-step DAG workflow over the current transaction graph. "
            "Steps 1 and 2 are independent. Step 1: run "
            "`betweenness_centrality` exactly once and retain its ten "
            "highest-scoring accounts. Step 2: run `closeness_centrality` exactly "
            "once and retain its ten highest-scoring accounts. Step 3 depends on "
            "both branches: report both rankings and their account-ID intersection "
            "without rerunning either algorithm."
        ),
    ),
    WorkloadSpec(
        name="pagerank_betweenness_dag",
        weight=1,
        query=(
            "Build a three-step DAG workflow over the current transaction graph. "
            "Steps 1 and 2 are independent. Step 1: run `pagerank` exactly once "
            "and retain its ten highest-scoring accounts. Step 2: run "
            "`betweenness_centrality` exactly once and retain its ten "
            "highest-scoring accounts. Step 3 depends on both branches: report "
            "both rankings and their account-ID intersection without rerunning "
            "either algorithm."
        ),
    ),
)


def cpu_gpu_dag_workloads(pyg_device: str) -> tuple[WorkloadSpec, ...]:
    """Return an exact three-way mix with one validated CPU-GPU DAG."""
    return (
        CPU_DAG_WORKLOADS[0],
        CPU_DAG_WORKLOADS[1],
        WorkloadSpec(
            name="pagerank_gcn_dag",
            weight=1,
            query=(
                "Build a three-step DAG workflow over the current transaction graph. "
                "Step 1 and Step 2 have no dependency and may run independently. "
                "Step 1: run `pagerank` exactly once and retain the ten accounts with "
                "the highest PageRank scores. Step 2: run "
                "`gcn_node_classification` exactly once using `prior_sar_count` as "
                "the node label, two GCN layers, 64 hidden channels, 50 epochs, "
                "learning rate 0.01, an 80/20 train-test split, and device "
                f"`{pyg_device}`; retain test accuracy and the returned suspicious "
                "node IDs. Step 3 depends on both Step 1 and Step 2: report the "
                "PageRank top ten, the GCN metrics, and the intersection between the "
                "top-ten account IDs and suspicious node IDs. Do not rerun either "
                "graph algorithm in Step 3."
            ),
            requires_pyg=True,
        ),
    )


def stress_cpu_gpu_dag_workloads(
    pyg_device: str,
    *,
    gcn_epochs: int,
    gcn_hidden_channels: int,
    gcn_layers: int,
) -> tuple[WorkloadSpec, ...]:
    """Equal mix of long CPU/LLM and long GPU workflows."""
    return (
        cpu_triple_centrality_workload(),
        CPU_DAG_WORKLOADS[1],
        stress_cpu_gpu_workload(
            pyg_device,
            gcn_epochs=gcn_epochs,
            gcn_hidden_channels=gcn_hidden_channels,
            gcn_layers=gcn_layers,
        ),
    )


def bankc_heavy_cpu_gpu_dag_workloads(
    pyg_device: str,
    *,
    betweenness_k: int = 128,
    gnn_epochs: int = 10,
    gnn_hidden_channels: int = 32,
    gnn_layers: int = 2,
) -> tuple[WorkloadSpec, ...]:
    """Return an equal, bounded CPU/GCN/GAT mix for the larger BankC graph.

    Every CPU betweenness invocation is explicitly sampled with ``k``.  In
    particular, this profile intentionally excludes closeness centrality and
    exact all-pairs betweenness because either can make a scale sweep
    impractical on the 10K-node/222K-edge AMLSimBankC graph.
    """
    if min(
        betweenness_k,
        gnn_epochs,
        gnn_hidden_channels,
        gnn_layers,
    ) < 1:
        raise ValueError("BankC heavy workload parameters must be positive")

    bounded_cpu = WorkloadSpec(
        name="bounded_betweenness_pagerank_dag",
        weight=1,
        query=(
            "Build exactly a three-step DAG workflow over the current AML "
            "transaction graph. Steps 1 and 2 have no dependency and may run "
            "independently. Step 1: run `betweenness_centrality` exactly once "
            "on the full graph with "
            f"`k={betweenness_k}`, `normalized=True`, `weight=None`, "
            "`endpoints=False`, and `seed=42`; retain the ten accounts with "
            "the highest betweenness-centrality scores. Step 2: run `pagerank` "
            "exactly once and retain the ten accounts with the highest PageRank "
            "scores. Step 3 depends on Steps 1 and 2: report both top-ten "
            "rankings and their account-ID intersection. Do not rerun either "
            "graph algorithm in Step 3."
        ),
    )
    page_rank_gcn = stress_cpu_gpu_workload(
        pyg_device,
        gcn_epochs=gnn_epochs,
        gcn_hidden_channels=gnn_hidden_channels,
        gcn_layers=gnn_layers,
        weight=1,
    )
    bounded_betweenness_gat = heavy_betweenness_gat_workload(
        pyg_device,
        betweenness_k=betweenness_k,
        gat_epochs=gnn_epochs,
        gat_hidden_channels=gnn_hidden_channels,
        gat_layers=gnn_layers,
        weight=1,
    )
    return bounded_cpu, page_rank_gcn, bounded_betweenness_gat


LEGACY_HYBRID_WORKLOADS = (
    WorkloadSpec(
        name="dag",
        weight=40,
        query="Check whether the current transaction graph is a directed acyclic graph.",
    ),
    WorkloadSpec(
        name="pagerank",
        weight=30,
        query=(
            "Run PageRank on the current transaction graph with max_iter=100 and "
            "return the top 10 accounts."
        ),
    ),
    WorkloadSpec(
        name="betweenness",
        weight=10,
        query=(
            "Compute betweenness centrality on the current transaction graph and "
            "return the top 10 accounts."
        ),
    ),
    WorkloadSpec(
        name="pyg_node_classification",
        weight=10,
        query=(
            "Train a 2-layer GCN for node classification using prior_sar_count as "
            "the node label, 50 epochs, learning rate 0.01, train ratio 0.8, and "
            "return test accuracy."
        ),
        requires_pyg=True,
    ),
    WorkloadSpec(
        name="pyg_link_prediction",
        weight=10,
        query=(
            "Run a 2-layer GCN link prediction model for 50 epochs with learning "
            "rate 0.01 and return AUC and the top 10 predicted links."
        ),
        requires_pyg=True,
    ),
)


def select_profile_workloads(
    profile: str,
    pyg_device: str,
    *,
    gcn_epochs: int = 500,
    gcn_hidden_channels: int = 128,
    gcn_layers: int = 3,
    heavy_betweenness_k: int = 128,
    heavy_gnn_epochs: int = 10,
    heavy_gnn_hidden_channels: int = 32,
    heavy_gnn_layers: int = 2,
) -> tuple[WorkloadSpec, ...]:
    profiles = {
        "cpu-dag": CPU_DAG_WORKLOADS,
        "cpu-gpu-dag": cpu_gpu_dag_workloads(pyg_device),
        "stress-cpu-gpu-dag": stress_cpu_gpu_dag_workloads(
            pyg_device,
            gcn_epochs=gcn_epochs,
            gcn_hidden_channels=gcn_hidden_channels,
            gcn_layers=gcn_layers,
        ),
        "bankc-heavy-cpu-gpu-dag": bankc_heavy_cpu_gpu_dag_workloads(
            pyg_device,
            betweenness_k=heavy_betweenness_k,
            gnn_epochs=heavy_gnn_epochs,
            gnn_hidden_channels=heavy_gnn_hidden_channels,
            gnn_layers=heavy_gnn_layers,
        ),
        "legacy-hybrid": LEGACY_HYBRID_WORKLOADS,
    }
    return profiles[profile]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {"sha": None, "dirty": None, "error": None}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        # Limit status collection to source paths so a large results directory does
        # not make benchmark startup depend on the number of prior experiments.
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain=v1",
                "--untracked-files=normal",
                "--",
                "aag",
                "scripts",
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        metadata.update({"sha": sha, "dirty": bool(status.strip())})
    except (OSError, subprocess.SubprocessError) as exc:
        metadata["error"] = f"{type(exc).__name__}: {exc}"
    return metadata


def _torch_device_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "importable": importlib.util.find_spec("torch") is not None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "devices": [],
    }
    if not metadata["importable"]:
        return metadata

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        device_count = torch.cuda.device_count() if cuda_available else 0
        metadata.update(
            {
                "torch_version": torch.__version__,
                "compiled_cuda_version": torch.version.cuda,
                "cudnn_version": (
                    torch.backends.cudnn.version()
                    if torch.backends.cudnn.is_available()
                    else None
                ),
                "cuda_available": cuda_available,
                "cuda_device_count": device_count,
            }
        )
        for index in range(device_count):
            properties = torch.cuda.get_device_properties(index)
            metadata["devices"].append(
                {
                    "logical_index": index,
                    "name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": list(
                        torch.cuda.get_device_capability(index)
                    ),
                }
            )
    except Exception as exc:
        metadata["error"] = f"{type(exc).__name__}: {exc}"
    return metadata


def collect_runtime_metadata() -> dict[str, Any]:
    distributions = (
        "yigraph",
        "torch",
        "torch-geometric",
        "networkx",
        "scipy",
        "sympy",
        "mcp",
        "llama-index",
        "ollama",
    )
    return {
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "packages": {
            distribution: _package_version(distribution)
            for distribution in distributions
        },
        "environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "YIGRAPH_PYG_DEVICE": os.environ.get("YIGRAPH_PYG_DEVICE"),
        },
        "git": _git_metadata(),
        "torch": _torch_device_metadata(),
    }


def validate_runtime(
    workloads: Sequence[WorkloadSpec],
    pyg_device: str,
    *,
    require_cuda: bool,
) -> None:
    """Fail before engine initialization instead of silently using CPU fallback."""
    if not any(workload.requires_pyg for workload in workloads):
        return

    missing = [
        module
        for module in ("torch", "torch_geometric")
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise RuntimeError(
            "PyG workload selected, but required modules are missing: "
            f"{', '.join(missing)}. Active Python: {sys.executable}."
        )

    requested_device = pyg_device.strip().lower()
    if require_cuda and not requested_device.startswith("cuda"):
        raise RuntimeError(
            "The cpu-gpu-dag profile requires an explicit CUDA device such as "
            "--pyg-device cuda:0; CPU and auto fallback are not valid measurements."
        )
    if not requested_device.startswith("cuda"):
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"PyG device {pyg_device!r} was requested, but the installed "
            f"PyTorch {torch.__version__} reports CUDA unavailable. Refusing "
            "to record a CPU fallback as a CPU-GPU benchmark."
        )

    try:
        device = torch.device(requested_device)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(f"Invalid PyG device {pyg_device!r}: {exc}") from exc

    logical_index = device.index
    if logical_index is None:
        logical_index = torch.cuda.current_device()
    if logical_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"PyG device {pyg_device!r} is unavailable: PyTorch exposes "
            f"{torch.cuda.device_count()} CUDA device(s)."
        )

    try:
        probe = torch.empty(1, device=device)
        del probe
    except (RuntimeError, AssertionError) as exc:
        raise RuntimeError(
            f"CUDA allocation probe failed on {pyg_device!r}: {exc}"
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a deterministic heterogeneous workload mix at every user level. "
            "The default cpu-dag profile uses three natural-language, multi-algorithm "
            "DAG workflows and never initializes PyG."
        )
    )
    parser.add_argument(
        "--profile",
        choices=(
            "cpu-dag",
            "cpu-gpu-dag",
            "stress-cpu-gpu-dag",
            "bankc-heavy-cpu-gpu-dag",
            "legacy-hybrid",
        ),
        default="cpu-dag",
        help=(
            "cpu-dag uses three CPU-only DAGs; cpu-gpu-dag uses two CPU DAGs "
            "and one PageRank+GCN DAG with equal weights; stress-cpu-gpu-dag "
            "uses longer CPU/LLM DAGs and a tunable long GCN; "
            "bankc-heavy-cpu-gpu-dag is an equal, large-graph-safe mix of "
            "bounded betweenness+PageRank, PageRank+GCN, and bounded "
            "betweenness+GAT DAGs; legacy-hybrid keeps the original "
            "single-algorithm weighted mix."
        ),
    )
    parser.add_argument(
        "--users",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64],
    )
    parser.add_argument(
        "--requests-per-user",
        type=int,
        default=3,
        help=(
            "3 makes the cpu-dag and cpu-gpu-dag equal mixes exact even at "
            "one user."
        ),
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup-rounds", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dataset", default="AMLSim1K")
    parser.add_argument("--dataset-type", default="graph")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--execution",
        choices=("shared", "serialized"),
        default="shared",
        help=(
            "shared runs true concurrent requests using request-scoped Scheduler/DAG "
            "state; serialized remains available as an FCFS queue baseline."
        ),
    )
    parser.add_argument(
        "--graph-init-policy",
        choices=("per-step", "preload-global"),
        default="per-step",
        help=(
            "per-step reproduces repeated MCP initialization; preload-global "
            "loads each engine once before timing and is valid only for workflows "
            "that keep using the immutable global graph."
        ),
    )
    parser.add_argument(
        "--reuse-engine-across-scales",
        action="store_true",
        help=(
            "Reuse one long-lived AAGEngine, loaded dataset, MCP workers, and "
            "preloaded NetworkX/PyG graphs across all user-count cases. This "
            "uses preload-global graph initialization."
        ),
    )
    parser.add_argument(
        "--pyg-device",
        default="cuda:0",
        help="Value exported as YIGRAPH_PYG_DEVICE for PyG MCP processes.",
    )
    parser.add_argument(
        "--llm-final-answer-num-predict",
        type=int,
        default=384,
        help=(
            "Maximum Ollama tokens for the final Markdown report only; DAG "
            "planning and structured JSON calls are not capped by this option."
        ),
    )
    parser.add_argument("--stress-gcn-epochs", type=int, default=500)
    parser.add_argument("--stress-gcn-hidden-channels", type=int, default=128)
    parser.add_argument("--stress-gcn-layers", type=int, default=3)
    parser.add_argument(
        "--heavy-betweenness-k",
        type=int,
        default=128,
        help=(
            "Sample count for both bounded betweenness branches in "
            "bankc-heavy-cpu-gpu-dag."
        ),
    )
    parser.add_argument(
        "--heavy-gnn-epochs",
        type=int,
        default=10,
        help="Epochs for both GCN and GAT in bankc-heavy-cpu-gpu-dag.",
    )
    parser.add_argument(
        "--heavy-gnn-hidden-channels",
        type=int,
        default=32,
        help="Hidden width for both GCN and GAT in bankc-heavy-cpu-gpu-dag.",
    )
    parser.add_argument(
        "--heavy-gnn-layers",
        type=int,
        default=2,
        help="Depth for both GCN and GAT in bankc-heavy-cpu-gpu-dag.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if any(users < 1 for users in args.users):
        parser.error("--users values must be positive")
    if args.requests_per_user < 1 or args.repetitions < 1:
        parser.error("--requests-per-user and --repetitions must be positive")
    if args.warmup_rounds < 0:
        parser.error("--warmup-rounds cannot be negative")
    if args.llm_final_answer_num_predict < 1:
        parser.error("--llm-final-answer-num-predict must be positive")
    if (
        args.stress_gcn_epochs < 1
        or args.stress_gcn_hidden_channels < 1
        or args.stress_gcn_layers < 1
    ):
        parser.error("stress GCN epochs, hidden channels, and layers must be positive")
    if min(
        args.heavy_betweenness_k,
        args.heavy_gnn_epochs,
        args.heavy_gnn_hidden_channels,
        args.heavy_gnn_layers,
    ) < 1:
        parser.error("heavy betweenness/GNN parameters must be positive")
    return args


async def main() -> int:
    args = parse_args()
    requested_graph_init_policy = args.graph_init_policy
    if args.reuse_engine_across_scales:
        # Keeping one process alive is insufficient under per-step mode because
        # every algorithm would still resend and rebuild the graph.  Scale reuse
        # therefore pins the immutable global graph in both MCP engines.
        args.graph_init_policy = "preload-global"
    os.environ["YIGRAPH_PYG_DEVICE"] = args.pyg_device
    os.environ["YIGRAPH_FINAL_ANSWER_NUM_PREDICT"] = str(
        args.llm_final_answer_num_predict
    )
    mixed_workloads = select_profile_workloads(
        args.profile,
        args.pyg_device,
        gcn_epochs=args.stress_gcn_epochs,
        gcn_hidden_channels=args.stress_gcn_hidden_channels,
        gcn_layers=args.stress_gcn_layers,
        heavy_betweenness_k=args.heavy_betweenness_k,
        heavy_gnn_epochs=args.heavy_gnn_epochs,
        heavy_gnn_hidden_channels=args.heavy_gnn_hidden_channels,
        heavy_gnn_layers=args.heavy_gnn_layers,
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_dir or Path("results") / f"fixed-mixed-{timestamp}"
    raw_dir = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = install_execution_logging(output_dir / "execution.log")
    print(f"EXECUTION_LOG={log_path.resolve()}", flush=True)
    print(f"BENCHMARK_PID={os.getpid()}", flush=True)

    manifest_path = output_dir / "manifest.json"
    failure_path = output_dir / "failure.json"
    summary_path = output_dir / "summary.csv"
    runtime = collect_runtime_metadata()

    manifest = {
        "experiment": "fixed_mixed",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "profile": args.profile,
        "users": args.users,
        "workloads": [
            {
                "name": workload.name,
                "weight": workload.weight,
                "query": workload.query,
                "requires_pyg": workload.requires_pyg,
            }
            for workload in mixed_workloads
        ],
        "requests_per_user": args.requests_per_user,
        "repetitions": args.repetitions,
        "warmup_rounds": args.warmup_rounds,
        "seed": args.seed,
        "dataset": args.dataset,
        "dataset_type": args.dataset_type,
        "execution": args.execution,
        "graph_init_policy": args.graph_init_policy,
        "requested_graph_init_policy": requested_graph_init_policy,
        "reuse_engine_across_scales": args.reuse_engine_across_scales,
        "cold_start_accounting": (
            "once_per_engine_session"
            if args.reuse_engine_across_scales
            else "once_per_case"
        ),
        "timeout_s": args.timeout,
        "pyg_device": args.pyg_device,
        "llm_final_answer_num_predict": args.llm_final_answer_num_predict,
        "stress_gcn": {
            "epochs": args.stress_gcn_epochs,
            "hidden_channels": args.stress_gcn_hidden_channels,
            "layers": args.stress_gcn_layers,
        },
        "bankc_heavy": {
            "betweenness_k": args.heavy_betweenness_k,
            "gnn_epochs": args.heavy_gnn_epochs,
            "gnn_hidden_channels": args.heavy_gnn_hidden_channels,
            "gnn_layers": args.heavy_gnn_layers,
        },
        "original_argv": sys.argv.copy(),
        "command": shlex.join([sys.executable, *sys.argv]),
        "git_sha": runtime["git"]["sha"],
        "git_dirty": runtime["git"]["dirty"],
        "cuda_visible_devices": runtime["environment"]["CUDA_VISIBLE_DEVICES"],
        "runtime": runtime,
        "output_dir": str(output_dir.resolve()),
        "total_cases": len(args.users) * args.repetitions,
        "completed_cases": [],
    }
    write_json(manifest_path, manifest)

    reports = []
    shared_engine_session: BenchmarkEngineSession | None = None

    async def finalize_shared_engine_session() -> None:
        if shared_engine_session is None:
            return
        await shared_engine_session.close()
        shared_engine_session.finalize_reports()
        manifest["engine_session"] = shared_engine_session.lifecycle_summary()
        for completed_case, report in zip(manifest["completed_cases"], reports):
            completed_case["shutdown_error"] = report["shutdown_error"]
        if reports:
            # finalize_reports() propagates the one session-level shutdown result
            # into every case. Refresh the CSV so it does not retain the earlier
            # pending/None value when shutdown itself fails.
            write_summary_csv(reports, summary_path)
        write_json(manifest_path, manifest)

    try:
        validate_runtime(
            mixed_workloads,
            args.pyg_device,
            require_cuda=args.profile
            in {
                "cpu-gpu-dag",
                "stress-cpu-gpu-dag",
                "bankc-heavy-cpu-gpu-dag",
            },
        )
        if args.reuse_engine_across_scales:
            shared_engine_session = BenchmarkEngineSession(
                dataset=args.dataset,
                dataset_type=args.dataset_type,
                graph_init_policy=args.graph_init_policy,
                initialize_pyg=any(
                    workload.requires_pyg for workload in mixed_workloads
                ),
                reuse_across_cases=True,
            )
            await shared_engine_session.start()
            manifest["engine_session"] = (
                shared_engine_session.lifecycle_summary()
            )
            write_json(manifest_path, manifest)
        for users in args.users:
            for repetition in range(1, args.repetitions + 1):
                run_seed = args.seed + repetition - 1
                request_plan, realized_counts = fixed_mixed_plan(
                    mixed_workloads,
                    users,
                    args.requests_per_user,
                    run_seed,
                )
                print(
                    f"[fixed-mixed] users={users} repetition={repetition}/"
                    f"{args.repetitions} seed={run_seed} counts={realized_counts}",
                    flush=True,
                )
                output_path = raw_dir / f"mixed-{users}u-r{repetition}.json"
                report_metadata = {
                    "experiment": "fixed_mixed",
                    "profile": args.profile,
                    "workload": "mixed",
                    "repetition": repetition,
                    "seed": run_seed,
                    "realized_counts": realized_counts,
                }
                if shared_engine_session is not None:
                    report = await shared_engine_session.run_case(
                        request_plan=request_plan,
                        execution=args.execution,
                        timeout_s=args.timeout,
                        warmup_rounds=args.warmup_rounds,
                        output_path=output_path,
                        metadata=report_metadata,
                    )
                else:
                    report = await run_benchmark(
                        request_plan=request_plan,
                        dataset=args.dataset,
                        dataset_type=args.dataset_type,
                        execution=args.execution,
                        timeout_s=args.timeout,
                        warmup_rounds=args.warmup_rounds,
                        output_path=output_path,
                        metadata=report_metadata,
                        graph_init_policy=args.graph_init_policy,
                    )
                reports.append(report)
                # Persist every completed case so an interrupted scale sweep keeps
                # both its summary and enough state to identify the last good level.
                write_summary_csv(reports, summary_path)
                manifest["completed_cases"].append(
                    {
                        "users": users,
                        "repetition": repetition,
                        "seed": run_seed,
                        "realized_counts": realized_counts,
                        "raw_report": str(output_path.resolve()),
                        "summary": report["summary"],
                        "shutdown_error": report["shutdown_error"],
                    }
                )
                write_json(manifest_path, manifest)
                print(
                    "BENCHMARK_RESULT="
                    + json.dumps(report["summary"], ensure_ascii=False),
                    flush=True,
                )
    except BaseException as exc:
        await finalize_shared_engine_session()
        LOGGER.exception("Fixed-mixed benchmark aborted")
        error = f"{type(exc).__name__}: {exc}"
        manifest.update(
            {
                "status": "failed",
                "finished_at": datetime.now().astimezone().isoformat(),
                "error": error,
            }
        )
        write_json(manifest_path, manifest)
        write_json(
            failure_path,
            {
                "failed_at": datetime.now().astimezone().isoformat(),
                "error": error,
                "completed_cases": len(reports),
                "execution_log": str(log_path.resolve()),
                "manifest": str(manifest_path.resolve()),
            },
        )
        raise

    await finalize_shared_engine_session()

    has_failures = any(
        report["summary"]["failed"] != 0 or report["shutdown_error"]
        for report in reports
    )
    manifest.update(
        {
            "status": "completed_with_failures" if has_failures else "completed",
            "finished_at": datetime.now().astimezone().isoformat(),
            "error": None,
            "summary_csv": str(summary_path.resolve()),
        }
    )
    write_json(manifest_path, manifest)

    print(f"BENCHMARK_OUTPUT_DIR={output_dir.resolve()}", flush=True)
    print(f"BENCHMARK_SUMMARY={summary_path.resolve()}", flush=True)
    print(f"BENCHMARK_MANIFEST={manifest_path.resolve()}", flush=True)
    return 1 if has_failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
