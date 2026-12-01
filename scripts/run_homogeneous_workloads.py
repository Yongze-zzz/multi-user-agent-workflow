#!/usr/bin/env python3
"""Run YiGraph homogeneous workloads across a multi-user concurrency sweep.

Each user submits exactly the same natural-language query within one benchmark
case.  Results are persisted incrementally so an interrupted sweep still keeps
the completed raw reports, summary rows, progress state, and execution log.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

from workload_benchmark_common import (
    BenchmarkEngineSession,
    WorkloadSpec,
    cpu_triple_centrality_workload,
    heavy_betweenness_gat_workload,
    homogeneous_plan,
    install_execution_logging,
    run_benchmark,
    stress_cpu_gpu_workload,
    write_summary_csv,
)


WORKLOADS = {
    "dag": WorkloadSpec(
        name="dag",
        query=(
            "Use a directed-graph acyclicity-checking algorithm to check whether "
            "the current transaction graph is a directed acyclic graph, and "
            "return the boolean result."
        ),
    ),
    "pagerank": WorkloadSpec(
        name="pagerank",
        query=(
            "Use PageRank to identify the ten most important accounts in the "
            "current transaction graph."
        ),
    ),
    "betweenness": WorkloadSpec(
        name="betweenness",
        query=(
            "Run betweenness centrality exactly once for all account nodes in "
            "the current transaction graph. Then sort the returned node-to-score "
            "mapping in descending score order and return exactly the ten "
            "highest-scoring accounts without recomputing betweenness centrality."
        ),
    ),
    "pyg_node_classification": WorkloadSpec(
        name="pyg_node_classification",
        query=(
            "On the current transaction graph, train a two-layer GCN for node "
            "classification using prior_sar_count as the node label, with 50 "
            "epochs, a learning rate of 0.01, and an 80/20 train-test split; "
            "report the test accuracy."
        ),
        requires_pyg=True,
    ),
    "pyg_link_prediction": WorkloadSpec(
        name="pyg_link_prediction",
        query=(
            "On the current transaction graph, train a two-layer GCN for link "
            "prediction for 50 epochs with a learning rate of 0.01; report the "
            "AUC and the ten highest-scoring predicted links."
        ),
        requires_pyg=True,
    ),
    "hybrid_cpu_gpu_dag": WorkloadSpec(
        name="hybrid_cpu_gpu_dag",
        query=(
            "Build a three-step DAG workflow over the current transaction graph. "
            "Step 1 and Step 2 have no dependency and may run independently. "
            "Step 1: run `pagerank` exactly once and retain the ten accounts with "
            "the highest PageRank scores. Step 2: run `gcn_node_classification` "
            "exactly once using `prior_sar_count` as the node label, two GCN "
            "layers, 64 hidden channels, 50 epochs, learning rate 0.01, an 80/20 "
            "train-test split, and device `cuda:0`; retain test accuracy and the "
            "returned suspicious node IDs. Step 3 depends on both Step 1 and "
            "Step 2: report the PageRank top ten, the GCN metrics, and the "
            "intersection between the top-ten account IDs and suspicious node "
            "IDs. Do not rerun either graph algorithm in Step 3."
        ),
        requires_pyg=True,
    ),
    "cpu_centrality_dag": WorkloadSpec(
        name="cpu_centrality_dag",
        query=(
            "Build a three-step DAG workflow over the current transaction graph. "
            "Step 1 and Step 2 have no dependency and may run independently. "
            "Step 1: run `pagerank` exactly once and retain the ten accounts with "
            "the highest PageRank scores. Step 2: run `degree_centrality` exactly "
            "once and retain the ten accounts with the highest degree-centrality "
            "scores. Step 3 depends on both Step 1 and Step 2: report both top-ten "
            "rankings and their account-ID intersection. Do not rerun either graph "
            "algorithm in Step 3."
        ),
    ),
}
WORKLOADS["cpu_triple_centrality_dag"] = cpu_triple_centrality_workload()
# Keep the workload visible in --help/choices. main() replaces this default with
# the exact CLI-selected intensity before validation and execution.
WORKLOADS["hybrid_cpu_gpu_stress_dag"] = stress_cpu_gpu_workload(
    "cuda:0",
    gcn_epochs=500,
    gcn_hidden_channels=128,
    gcn_layers=3,
)
WORKLOADS["hybrid_betweenness_gat_dag"] = heavy_betweenness_gat_workload(
    "cuda:0",
    betweenness_k=512,
    gat_epochs=100,
    gat_hidden_channels=128,
    gat_layers=3,
)


LOGGER = logging.getLogger("yigraph.homogeneous_benchmark")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def validate_runtime(workloads: list[WorkloadSpec], pyg_device: str) -> None:
    """Fail early with an actionable error when the wrong Python is used."""
    engine_modules = ("sympy", "networkx", "scipy", "mcp", "ollama", "llama_index")
    missing = [
        module for module in engine_modules if importlib.util.find_spec(module) is None
    ]
    if missing:
        project_python = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"
        raise RuntimeError(
            "YiGraph engine dependencies are missing from the active interpreter: "
            f"{', '.join(missing)}. Active Python: {sys.executable}. "
            f"Use {project_python} or install the project with the engine extra."
        )

    if not any(workload.requires_pyg for workload in workloads):
        return

    pyg_modules = ("torch", "torch_geometric")
    missing_pyg = [
        module for module in pyg_modules if importlib.util.find_spec(module) is None
    ]
    if missing_pyg:
        raise RuntimeError(
            "PyG workload selected, but required modules are missing: "
            f"{', '.join(missing_pyg)}. Active Python: {sys.executable}. "
            "Install YiGraph with the engine and PyG extras before running this workload."
        )

    if pyg_device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"PyG device {pyg_device!r} was requested, but the installed "
                f"PyTorch {torch.__version__} reports CUDA unavailable."
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one query type at a time over 1/2/4/... concurrent users. "
            "Startup and optional warmup are excluded from request latency."
        )
    )
    parser.add_argument(
        "--users",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64],
    )
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=tuple(WORKLOADS),
        default=["dag", "pagerank", "betweenness"],
        help="PyG workloads are opt-in because they require CUDA/PyG setup.",
    )
    parser.add_argument("--requests-per-user", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup-rounds", type=int, default=0)
    parser.add_argument("--dataset", default="AMLSim1K")
    parser.add_argument("--dataset-type", default="graph")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--execution", choices=("shared", "serialized"), default="shared"
    )
    parser.add_argument(
        "--graph-init-policy",
        choices=("per-step", "preload-global"),
        default="per-step",
        help=(
            "per-step reproduces the current MCP initialization path; "
            "preload-global initializes each engine once before measurement and "
            "reuses the immutable global graph (subgraph workflows are rejected)."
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
    parser.add_argument(
        "--stress-gcn-epochs",
        type=int,
        default=500,
        help="Epochs used only by hybrid_cpu_gpu_stress_dag (real work, no sleeps).",
    )
    parser.add_argument(
        "--stress-gcn-hidden-channels",
        type=int,
        default=128,
        help="Hidden width used only by hybrid_cpu_gpu_stress_dag.",
    )
    parser.add_argument(
        "--stress-gcn-layers",
        type=int,
        default=3,
        help="GCN depth used only by hybrid_cpu_gpu_stress_dag.",
    )
    parser.add_argument(
        "--heavy-betweenness-k",
        type=int,
        default=512,
        help="Sample count used only by hybrid_betweenness_gat_dag.",
    )
    parser.add_argument(
        "--heavy-gat-epochs",
        type=int,
        default=100,
        help="GAT epochs used only by hybrid_betweenness_gat_dag.",
    )
    parser.add_argument(
        "--heavy-gat-hidden-channels",
        type=int,
        default=128,
        help="GAT hidden width used only by hybrid_betweenness_gat_dag.",
    )
    parser.add_argument(
        "--heavy-gat-layers",
        type=int,
        default=3,
        help="GAT depth used only by hybrid_betweenness_gat_dag.",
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
        parser.error("heavy GCN epochs, hidden channels, and layers must be positive")
    if min(
        args.heavy_betweenness_k,
        args.heavy_gat_epochs,
        args.heavy_gat_hidden_channels,
        args.heavy_gat_layers,
    ) < 1:
        parser.error("heavy betweenness/GAT parameters must be positive")
    return args


async def main() -> int:
    args = parse_args()
    requested_graph_init_policy = args.graph_init_policy
    if args.reuse_engine_across_scales:
        # A long-lived process alone would still resend/rebuild the graph before
        # every algorithm under per-step mode. Reuse mode therefore makes the
        # intended steady-state accounting explicit and keeps the graph resident.
        args.graph_init_policy = "preload-global"
    os.environ["YIGRAPH_PYG_DEVICE"] = args.pyg_device
    os.environ["YIGRAPH_FINAL_ANSWER_NUM_PREDICT"] = str(
        args.llm_final_answer_num_predict
    )
    workloads = dict(WORKLOADS)
    workloads["hybrid_cpu_gpu_stress_dag"] = stress_cpu_gpu_workload(
        args.pyg_device,
        gcn_epochs=args.stress_gcn_epochs,
        gcn_hidden_channels=args.stress_gcn_hidden_channels,
        gcn_layers=args.stress_gcn_layers,
    )
    workloads["hybrid_betweenness_gat_dag"] = heavy_betweenness_gat_workload(
        args.pyg_device,
        betweenness_k=args.heavy_betweenness_k,
        gat_epochs=args.heavy_gat_epochs,
        gat_hidden_channels=args.heavy_gat_hidden_channels,
        gat_layers=args.heavy_gat_layers,
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_dir or Path("results") / f"homogeneous-{timestamp}"
    raw_dir = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = install_execution_logging(output_dir / "execution.log")
    print(f"EXECUTION_LOG={log_path.resolve()}", flush=True)
    print(f"BENCHMARK_PID={os.getpid()}", flush=True)

    manifest = {
        "experiment": "homogeneous",
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "users": args.users,
        "workloads": {
            name: {
                "query": workloads[name].query,
                "requires_pyg": workloads[name].requires_pyg,
            }
            for name in args.workloads
        },
        "requests_per_user": args.requests_per_user,
        "repetitions": args.repetitions,
        "warmup_rounds": args.warmup_rounds,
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
        "engine_mode": "normal",
        "timeout_s": args.timeout,
        "pyg_device": args.pyg_device,
        "llm_final_answer_num_predict": args.llm_final_answer_num_predict,
        "stress_gcn": {
            "epochs": args.stress_gcn_epochs,
            "hidden_channels": args.stress_gcn_hidden_channels,
            "layers": args.stress_gcn_layers,
        },
        "heavy_betweenness_gat": {
            "betweenness_k": args.heavy_betweenness_k,
            "gat_epochs": args.heavy_gat_epochs,
            "gat_hidden_channels": args.heavy_gat_hidden_channels,
            "gat_layers": args.heavy_gat_layers,
        },
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "output_dir": str(output_dir.resolve()),
    }
    manifest_path = output_dir / "manifest.json"
    progress_path = output_dir / "progress.json"
    failure_path = output_dir / "failure.json"
    summary_path = output_dir / "summary.csv"
    write_json(manifest_path, manifest)

    total_cases = len(args.workloads) * len(args.users) * args.repetitions
    progress = {
        "status": "running",
        "total_cases": total_cases,
        "completed_cases": 0,
        "current_case": None,
        "completed": [],
    }
    write_json(progress_path, progress)

    LOGGER.info("Homogeneous benchmark manifest: %s", manifest_path.resolve())
    LOGGER.info(
        "Runtime: python=%s version=%s pyg_device=%s",
        sys.executable,
        platform.python_version(),
        args.pyg_device,
    )
    LOGGER.info("Natural-language workloads: %s", manifest["workloads"])
    if (
        args.reuse_engine_across_scales
        and requested_graph_init_policy != args.graph_init_policy
    ):
        LOGGER.info(
            "Engine reuse enabled: graph-init policy promoted from %s to %s",
            requested_graph_init_policy,
            args.graph_init_policy,
        )

    reports = []
    shared_engine_session: BenchmarkEngineSession | None = None

    async def finalize_shared_engine_session() -> None:
        if shared_engine_session is None:
            return
        await shared_engine_session.close()
        shared_engine_session.finalize_reports()
        manifest["engine_session"] = shared_engine_session.lifecycle_summary()
        for completed_case, report in zip(progress["completed"], reports):
            completed_case["shutdown_error"] = report["shutdown_error"]
        write_json(progress_path, progress)
        write_json(manifest_path, manifest)

    try:
        validate_runtime(
            [workloads[name] for name in args.workloads],
            args.pyg_device,
        )
        if args.reuse_engine_across_scales:
            shared_engine_session = BenchmarkEngineSession(
                dataset=args.dataset,
                dataset_type=args.dataset_type,
                graph_init_policy=args.graph_init_policy,
                initialize_pyg=any(
                    workloads[name].requires_pyg for name in args.workloads
                ),
                reuse_across_cases=True,
            )
            await shared_engine_session.start()
            manifest["engine_session"] = (
                shared_engine_session.lifecycle_summary()
            )
            write_json(manifest_path, manifest)
        for workload_name in args.workloads:
            workload = workloads[workload_name]
            for users in args.users:
                for repetition in range(1, args.repetitions + 1):
                    case = {
                        "workload": workload_name,
                        "users": users,
                        "repetition": repetition,
                        "query": workload.query,
                    }
                    progress["current_case"] = case
                    write_json(progress_path, progress)
                    LOGGER.info(
                        "CASE_START workload=%s users=%d repetition=%d/%d query=%r",
                        workload_name,
                        users,
                        repetition,
                        args.repetitions,
                        workload.query,
                    )

                    output_path = raw_dir / (
                        f"{workload_name}-{users}u-r{repetition}.json"
                    )
                    request_plan = homogeneous_plan(
                        workload, users, args.requests_per_user
                    )
                    report_metadata = {
                        "experiment": "homogeneous",
                        "workload": workload_name,
                        "repetition": repetition,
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

                    # Persist after every case. An interrupted long sweep therefore
                    # retains all completed summary rows instead of only raw logs.
                    write_summary_csv(reports, summary_path)
                    completed_case = {
                        **case,
                        "raw_report": str(output_path.resolve()),
                        "summary": report["summary"],
                        "shutdown_error": report["shutdown_error"],
                    }
                    progress["completed"].append(completed_case)
                    progress["completed_cases"] = len(reports)
                    progress["current_case"] = None
                    write_json(progress_path, progress)
                    LOGGER.info(
                        "CASE_END workload=%s users=%d repetition=%d summary=%s",
                        workload_name,
                        users,
                        repetition,
                        json.dumps(report["summary"], ensure_ascii=False),
                    )
    except BaseException as exc:
        await finalize_shared_engine_session()
        LOGGER.exception("Homogeneous benchmark aborted")
        error = f"{type(exc).__name__}: {exc}"
        progress["status"] = "failed"
        progress["error"] = error
        write_json(progress_path, progress)
        write_json(
            failure_path,
            {
                "failed_at": datetime.now().astimezone().isoformat(),
                "error": error,
                "current_case": progress["current_case"],
                "completed_cases": len(reports),
                "execution_log": str(log_path.resolve()),
            },
        )
        manifest["status"] = "failed"
        manifest["finished_at"] = datetime.now().astimezone().isoformat()
        manifest["error"] = error
        write_json(manifest_path, manifest)
        raise

    await finalize_shared_engine_session()

    has_failures = any(
        report["summary"]["failed"] != 0 or report["shutdown_error"]
        for report in reports
    )
    final_status = "completed_with_failures" if has_failures else "completed"
    progress["status"] = final_status
    progress["current_case"] = None
    write_json(progress_path, progress)
    manifest["status"] = final_status
    manifest["finished_at"] = datetime.now().astimezone().isoformat()
    write_json(manifest_path, manifest)

    print(f"BENCHMARK_OUTPUT_DIR={output_dir.resolve()}", flush=True)
    print(f"BENCHMARK_SUMMARY={summary_path.resolve()}", flush=True)
    print(f"BENCHMARK_PROGRESS={progress_path.resolve()}", flush=True)
    return 1 if has_failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
