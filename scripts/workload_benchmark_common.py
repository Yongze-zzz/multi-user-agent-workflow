#!/usr/bin/env python3
"""Shared primitives for YiGraph end-to-end multi-user workload experiments."""

from __future__ import annotations

import asyncio
import atexit
import csv
import json
import math
import logging
import statistics
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

# When a benchmark is launched as ``python scripts/<name>.py``, Python puts the
# scripts directory (not the repository root) first on sys.path.  Pin imports to
# this checkout so an older site-packages installation of ``aag`` cannot shadow
# the code being benchmarked.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:
    from aag.engine.aag_engine import AAGEngine


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    query: str
    weight: float = 1.0
    requires_pyg: bool = False


@dataclass
class RequestRecord:
    user_id: int
    request_id: int
    workload: str
    query: str
    arrival_s: float
    service_start_s: float
    end_s: float
    queue_s: float
    latency_s: float
    status: str
    error: str | None
    result_output: Any
    result_preview: str


def cpu_triple_centrality_workload(*, weight: float = 1.0) -> WorkloadSpec:
    """A deterministic long CPU/LLM DAG using three exact ranking kernels."""
    return WorkloadSpec(
        name="cpu_triple_centrality_dag",
        weight=weight,
        query=(
            "Build exactly a four-step DAG workflow over the current transaction "
            "graph. Steps 1, 2, and 3 have no dependency and may run independently. "
            "Step 1: run `betweenness_centrality` exactly once on the full graph "
            "using exact computation without node sampling, and retain the ten "
            "accounts with the highest scores. Step 2: run `closeness_centrality` "
            "exactly once on the full graph and retain the ten accounts with the "
            "highest scores. Step 3: run `pagerank` exactly once on the full graph "
            "and retain the ten accounts with the highest scores. Step 4 depends "
            "on Steps 1, 2, and 3: report all three top-ten rankings and the "
            "account-ID intersection shared by all three rankings. Do not rerun "
            "any graph algorithm in Step 4."
        ),
    )


def stress_cpu_gpu_workload(
    pyg_device: str,
    *,
    gcn_epochs: int = 500,
    gcn_hidden_channels: int = 128,
    gcn_layers: int = 3,
    weight: float = 1.0,
) -> WorkloadSpec:
    """A validated PageRank+GCN DAG with tunable, real GPU training work."""
    return WorkloadSpec(
        name="hybrid_cpu_gpu_stress_dag",
        weight=weight,
        query=(
            "Build exactly a three-step DAG workflow over the current transaction "
            "graph. Steps 1 and 2 have no dependency and may run independently. "
            "Step 1: run `pagerank` exactly once and retain the ten accounts with "
            "the highest PageRank scores. Step 2: run `gcn_node_classification` "
            "exactly once using `prior_sar_count` as the node label, "
            f"{gcn_layers} GCN layers, {gcn_hidden_channels} hidden channels, "
            f"{gcn_epochs} epochs, learning rate 0.01, an 80/20 train-test split, "
            f"and device `{pyg_device}`; retain test accuracy and the returned "
            "suspicious node IDs. Step 3 depends on Steps 1 and 2: report the "
            "PageRank top ten, the GCN metrics, and the intersection between the "
            "top-ten account IDs and suspicious node IDs. Do not rerun either "
            "graph algorithm in Step 3."
        ),
        requires_pyg=True,
    )


def heavy_betweenness_gat_workload(
    pyg_device: str,
    *,
    betweenness_k: int = 512,
    gat_epochs: int = 100,
    gat_hidden_channels: int = 128,
    gat_layers: int = 3,
    weight: float = 1.0,
) -> WorkloadSpec:
    """A tunable CPU-betweenness + GPU-GAT workflow for larger graphs."""
    if min(
        betweenness_k,
        gat_epochs,
        gat_hidden_channels,
        gat_layers,
    ) < 1:
        raise ValueError("heavy betweenness/GAT parameters must be positive")

    return WorkloadSpec(
        name="hybrid_betweenness_gat_dag",
        weight=weight,
        query=(
            "Build exactly a three-step DAG workflow over the current AML "
            "transaction graph. Steps 1 and 2 have no dependency and may run "
            "independently. Step 1: run `betweenness_centrality` exactly once on "
            "the full graph with "
            f"`k={betweenness_k}`, `normalized=True`, `weight=None`, "
            "`endpoints=False`, and `seed=42`; retain the ten accounts with the "
            "highest betweenness-centrality scores. Step 2: run "
            "`gat_node_classification` exactly once using `prior_sar_count` as "
            "the node label, "
            f"{gat_layers} GAT layers, {gat_hidden_channels} hidden channels, "
            f"{gat_epochs} epochs, learning rate 0.005, an 80/20 train-test "
            f"split, and device `{pyg_device}`; retain test accuracy, final "
            "loss, and the returned suspicious node IDs. Step 3 depends on "
            "Steps 1 and 2: report the betweenness top ten, the GAT metrics, and "
            "the intersection between the top-ten account IDs and suspicious "
            "node IDs. Do not rerun either graph algorithm in Step 3."
        ),
        requires_pyg=True,
    )


class _TeeStream:
    """Mirror text writes to the original console and an experiment log file."""

    def __init__(self, console, log_file, lock: threading.Lock):
        self.console = console
        self.log_file = log_file
        self.lock = lock

    @property
    def encoding(self):
        return getattr(self.console, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self.console, "errors", "replace")

    def write(self, text):
        with self.lock:
            self.console.write(text)
            self.log_file.write(text)
        return len(text)

    def flush(self):
        with self.lock:
            self.console.flush()
            self.log_file.flush()

    def isatty(self):
        return self.console.isatty()

    def fileno(self):
        return self.console.fileno()


class _ExecutionLogCapture:
    def __init__(self, output_path: Path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = output_path.open("a", encoding="utf-8", buffering=1)
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.lock = threading.Lock()
        self.stdout_tee = _TeeStream(self.original_stdout, self.log_file, self.lock)
        self.stderr_tee = _TeeStream(self.original_stderr, self.log_file, self.lock)
        self.root_logger = logging.getLogger()
        self.original_log_level = self.root_logger.level
        self.added_handler: logging.Handler | None = None

    def install(self) -> None:
        sys.stdout = self.stdout_tee
        sys.stderr = self.stderr_tee
        handler: logging.Handler
        if not self.root_logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
        else:
            # Existing handlers retain the pre-tee stderr object, so add a
            # log-only handler to guarantee persistence without double-printing.
            handler = logging.StreamHandler(self.log_file)
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        self.root_logger.addHandler(handler)
        self.added_handler = handler
        self.root_logger.setLevel(logging.INFO)

    def close(self) -> None:
        if sys.stdout is self.stdout_tee:
            sys.stdout = self.original_stdout
        if sys.stderr is self.stderr_tee:
            sys.stderr = self.original_stderr
        if self.added_handler is not None:
            self.root_logger.removeHandler(self.added_handler)
            self.added_handler.close()
        self.root_logger.setLevel(self.original_log_level)
        self.log_file.flush()
        self.log_file.close()


_ACTIVE_LOG_CAPTURE: _ExecutionLogCapture | None = None


def install_execution_logging(output_path: Path) -> Path:
    """Persist console output and logging for the lifetime of the process."""
    global _ACTIVE_LOG_CAPTURE
    if _ACTIVE_LOG_CAPTURE is not None:
        return output_path
    _ACTIVE_LOG_CAPTURE = _ExecutionLogCapture(output_path)
    _ACTIVE_LOG_CAPTURE.install()
    atexit.register(_ACTIVE_LOG_CAPTURE.close)
    return output_path


def _json_safe_result(result: Any) -> Any:
    try:
        json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError, OverflowError):
        return str(result)
    return result


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * fraction) - 1))
    return ordered[index]


def homogeneous_plan(
    workload: WorkloadSpec,
    users: int,
    requests_per_user: int,
) -> list[list[WorkloadSpec]]:
    return [[workload] * requests_per_user for _ in range(users)]


def fixed_mixed_plan(
    workloads: Sequence[WorkloadSpec],
    users: int,
    requests_per_user: int,
    seed: int,
) -> tuple[list[list[WorkloadSpec]], dict[str, int]]:
    """Build a deterministic plan using largest-remainder weight allocation."""
    import random

    if not workloads:
        raise ValueError("At least one workload is required")
    if any(workload.weight < 0 for workload in workloads):
        raise ValueError("Workload weights must be non-negative")

    total_weight = sum(workload.weight for workload in workloads)
    if total_weight <= 0:
        raise ValueError("At least one workload weight must be positive")

    total_requests = users * requests_per_user
    exact_counts = [
        total_requests * workload.weight / total_weight for workload in workloads
    ]
    counts = [int(count) for count in exact_counts]
    remainder = total_requests - sum(counts)
    order = sorted(
        range(len(workloads)),
        key=lambda index: (exact_counts[index] - counts[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1

    requests: list[WorkloadSpec] = []
    realized_counts: dict[str, int] = {}
    for workload, count in zip(workloads, counts):
        requests.extend([workload] * count)
        realized_counts[workload.name] = count

    random.Random(seed).shuffle(requests)
    plans: list[list[WorkloadSpec]] = [[] for _ in range(users)]
    for index, workload in enumerate(requests):
        plans[index % users].append(workload)

    if any(len(plan) != requests_per_user for plan in plans):
        raise AssertionError("Mixed workload planner produced uneven per-user plans")
    return plans, realized_counts


def _graph_payload(engine: "AAGEngine") -> dict[str, Any]:
    scheduler = engine.scheduler
    if scheduler.global_graph is None:
        raise RuntimeError("Selected dataset did not load a global graph")

    payload: dict[str, Any] = {
        "vertices": [vertex.to_dict() for vertex in scheduler.global_graph.vertices],
        "edges": [edge.to_dict() for edge in scheduler.global_graph.edges],
    }
    if scheduler.current_graph_dataset is not None:
        payload["dataset_config"] = scheduler.current_graph_dataset.to_dict()
    return payload


async def _initialize_graph_engines(
    engine: "AAGEngine", initialize_pyg: bool
) -> None:
    computing_engine = engine.scheduler.computing_engine
    if not computing_engine._initialized:
        required_engines = {"networkx"}
        if initialize_pyg:
            required_engines.add("pyg")
        await computing_engine.initialize(required_engines=required_engines)

    payload = _graph_payload(engine)
    algorithms = ["initialize_graph"]
    if initialize_pyg:
        if "pyg" not in computing_engine.clients:
            raise RuntimeError(
                "PyG workload requested, but the PyG MCP engine is unavailable. "
                "Install yigraph[pyg] and verify torch.cuda.is_available()."
            )
        algorithms.append("initialize_graph_pyg")

    for algorithm in algorithms:
        result = await computing_engine.ensure_graph_initialized(
            algorithm,
            payload,
            global_graph=engine.scheduler.global_graph,
            is_global_graph=True,
        )
        if not result.get("success", False):
            raise RuntimeError(
                f"Failed to initialize {algorithm}: "
                f"{result.get('error') or result.get('summary') or result}"
            )


def _summarize_records(
    records: Sequence[RequestRecord],
    wall_s: float,
    max_active: int,
) -> dict[str, Any]:
    successful = [record for record in records if record.status == "ok"]
    successful_latencies = [record.latency_s for record in successful]
    successful_queue_times = [record.queue_s for record in successful]
    all_latencies = [record.latency_s for record in records]

    workload_summary: dict[str, dict[str, Any]] = {}
    for workload_name in sorted({record.workload for record in records}):
        workload_records = [
            record for record in records if record.workload == workload_name
        ]
        workload_successes = [
            record for record in workload_records if record.status == "ok"
        ]
        workload_latencies = [record.latency_s for record in workload_successes]
        workload_summary[workload_name] = {
            "requests": len(workload_records),
            "successful": len(workload_successes),
            "success_rate": (
                len(workload_successes) / len(workload_records)
                if workload_records
                else 0.0
            ),
            "latency_mean_s": (
                statistics.fmean(workload_latencies) if workload_latencies else None
            ),
            "latency_p95_s": percentile(workload_latencies, 0.95),
        }

    return {
        "requests": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "success_rate": len(successful) / len(records) if records else 0.0,
        "wall_s": wall_s,
        "throughput_requests_per_s": len(records) / wall_s if wall_s else 0.0,
        "successful_throughput_requests_per_s": (
            len(successful) / wall_s if wall_s else 0.0
        ),
        "latency_mean_s": (
            statistics.fmean(successful_latencies) if successful_latencies else None
        ),
        "latency_p50_s": percentile(successful_latencies, 0.50),
        "latency_p95_s": percentile(successful_latencies, 0.95),
        "latency_p99_s": percentile(successful_latencies, 0.99),
        "latency_max_s": max(successful_latencies) if successful_latencies else None,
        "queue_mean_s": (
            statistics.fmean(successful_queue_times)
            if successful_queue_times
            else None
        ),
        "queue_p95_s": percentile(successful_queue_times, 0.95),
        "failed_latency_mean_s": (
            statistics.fmean(
                record.latency_s for record in records if record.status != "ok"
            )
            if len(successful) != len(records)
            else None
        ),
        "all_latency_mean_s": statistics.fmean(all_latencies) if all_latencies else None,
        "max_active_requests": max_active,
        "by_workload": workload_summary,
    }


def _validate_request_plan(
    request_plan: Sequence[Sequence[WorkloadSpec]],
    execution: str,
) -> tuple[int, int]:
    if execution not in {"shared", "serialized"}:
        raise ValueError("execution must be 'shared' or 'serialized'")
    if not request_plan or any(not plan for plan in request_plan):
        raise ValueError("Every user must have at least one planned request")

    users = len(request_plan)
    requests_per_user = len(request_plan[0])
    if any(len(plan) != requests_per_user for plan in request_plan):
        raise ValueError("Every user must have the same number of requests")
    return users, requests_per_user


def _write_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


class BenchmarkEngineSession:
    """Own one AAGEngine across one or more independently reported cases."""

    def __init__(
        self,
        *,
        dataset: str,
        dataset_type: str,
        graph_init_policy: str,
        initialize_pyg: bool,
        reuse_across_cases: bool,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.dataset_type = dataset_type
        self.graph_init_policy = graph_init_policy
        self.initialize_pyg = initialize_pyg
        self.reuse_across_cases = reuse_across_cases
        self.engine_factory = engine_factory
        self.session_id = f"engine-{uuid.uuid4().hex}"
        self.engine: Any = None
        self.status = "created"
        self.initialization_s = 0.0
        self.initialization_breakdown_s = {
            "lazy_imports": 0.0,
            "engine_construct": 0.0,
            "dataset_load": 0.0,
            "mcp_connect_and_graph_preload": 0.0,
        }
        self.case_count = 0
        self.shutdown_error: str | None = None
        self.shutdown_attempted = False
        self._warmed_workloads: set[tuple[str, str]] = set()
        self._reports: list[tuple[dict[str, Any], Path]] = []

    async def start(self) -> None:
        if self.engine is not None:
            return

        # Start before the first lazy YiGraph import. Importing the model stack,
        # PyTorch/PyG and MCP modules is part of cold start, but request latency
        # begins only after this session is ready.
        init_started = time.perf_counter()
        self.status = "starting"
        try:
            if self.engine_factory is None:
                imports_started = time.perf_counter()
                from aag.config.engine_config import load_config_from_yaml
                from aag.engine.aag_engine import AAGEngine
                from aag.utils.path_utils import DEFAULT_CONFIG_PATH

                self.initialization_breakdown_s["lazy_imports"] = (
                    time.perf_counter() - imports_started
                )

                def default_engine_factory() -> Any:
                    return AAGEngine(
                        load_config_from_yaml(str(DEFAULT_CONFIG_PATH))
                    )

                engine_factory = default_engine_factory
            else:
                engine_factory = self.engine_factory

            engine_construct_started = time.perf_counter()
            self.engine = engine_factory()
            self.engine.scheduler.computing_engine.configure_graph_init_policy(
                self.graph_init_policy
            )
            self.initialization_breakdown_s["engine_construct"] = (
                time.perf_counter() - engine_construct_started
            )

            dataset_load_started = time.perf_counter()
            selected = self.engine.specific_dataset(self.dataset, self.dataset_type)
            if selected is None and self.engine.scheduler.global_graph is None:
                raise RuntimeError(
                    f"Dataset not found or not selected: {self.dataset}"
                )
            self.initialization_breakdown_s["dataset_load"] = (
                time.perf_counter() - dataset_load_started
            )

            mcp_graph_init_started = time.perf_counter()
            await _initialize_graph_engines(self.engine, self.initialize_pyg)
            self.initialization_breakdown_s["mcp_connect_and_graph_preload"] = (
                time.perf_counter() - mcp_graph_init_started
            )
            self.status = "ready"
        except BaseException:
            self.status = "start_failed"
            raise
        finally:
            self.initialization_s = time.perf_counter() - init_started

    def lifecycle_summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "status": self.status,
            "reuse_across_cases": self.reuse_across_cases,
            "dataset": self.dataset,
            "dataset_type": self.dataset_type,
            "graph_init_policy": self.graph_init_policy,
            "initialized_engines": (
                ["networkx", "pyg"] if self.initialize_pyg else ["networkx"]
            ),
            "initialization_s": self.initialization_s,
            "initialization_breakdown_s": dict(
                self.initialization_breakdown_s
            ),
            "completed_cases": self.case_count,
            "shutdown_attempted": self.shutdown_attempted,
            "shutdown_error": self.shutdown_error,
        }

    async def run_case(
        self,
        *,
        request_plan: Sequence[Sequence[WorkloadSpec]],
        execution: str,
        timeout_s: float,
        warmup_rounds: int,
        output_path: Path,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        if self.engine is None or self.status != "ready":
            raise RuntimeError("BenchmarkEngineSession.start() must complete first")
        if any(
            workload.requires_pyg
            for user_plan in request_plan
            for workload in user_plan
        ) and not self.initialize_pyg:
            raise RuntimeError(
                "This engine session was started without PyG, but the case "
                "contains a PyG workload."
            )

        users, requests_per_user = _validate_request_plan(request_plan, execution)
        unique_workloads = {
            (workload.name, workload.query): workload
            for user_plan in request_plan
            for workload in user_plan
        }
        workloads_to_warm = [
            workload
            for key, workload in unique_workloads.items()
            if key not in self._warmed_workloads
        ]
        warmup_started = time.perf_counter()
        for _ in range(warmup_rounds):
            for workload in workloads_to_warm:
                await asyncio.wait_for(
                    self.engine.run(workload.query, mode="normal"),
                    timeout=timeout_s,
                )
        warmup_s = time.perf_counter() - warmup_started
        if warmup_rounds:
            self._warmed_workloads.update(
                (workload.name, workload.query) for workload in workloads_to_warm
            )

        start_gate = asyncio.Event()
        fcfs_lock = asyncio.Lock() if execution == "serialized" else None
        records: list[RequestRecord] = []
        active = 0
        max_active = 0
        active_lock = asyncio.Lock()
        benchmark_started = time.perf_counter()

        async def execute_request(
            user_id: int,
            request_id: int,
            workload: WorkloadSpec,
        ) -> None:
            nonlocal active, max_active
            await start_gate.wait()
            arrival = time.perf_counter()
            service_start = arrival
            status = "ok"
            error: str | None = None
            result: Any = None
            # The raw-report stem is unique across scale and repetition cases,
            # so request/stage IDs remain unambiguous even on one long-lived engine.
            case_id = output_path.stem
            correlated_request_id = f"{case_id}-u{user_id}-r{request_id}"

            try:
                if fcfs_lock is not None:
                    async with fcfs_lock:
                        service_start = time.perf_counter()
                        async with active_lock:
                            active += 1
                            max_active = max(max_active, active)
                        try:
                            result = await asyncio.wait_for(
                                self.engine.run(
                                    workload.query,
                                    mode="normal",
                                    request_id=correlated_request_id,
                                    trace_id=correlated_request_id,
                                    tenant_id=f"user-{user_id}",
                                    workload=workload.name,
                                ),
                                timeout=timeout_s,
                            )
                        finally:
                            async with active_lock:
                                active -= 1
                else:
                    async with active_lock:
                        active += 1
                        max_active = max(max_active, active)
                    try:
                        result = await asyncio.wait_for(
                            self.engine.run(
                                workload.query,
                                mode="normal",
                                request_id=correlated_request_id,
                                trace_id=correlated_request_id,
                                tenant_id=f"user-{user_id}",
                                workload=workload.name,
                            ),
                            timeout=timeout_s,
                        )
                    finally:
                        async with active_lock:
                            active -= 1
            except asyncio.TimeoutError:
                status = "timeout"
                error = f"request exceeded {timeout_s:.1f}s"
            except BaseException as exc:
                status = "error"
                error = f"{type(exc).__name__}: {exc}"

            ended = time.perf_counter()
            records.append(
                RequestRecord(
                    user_id=user_id,
                    request_id=request_id,
                    workload=workload.name,
                    query=workload.query,
                    arrival_s=arrival - benchmark_started,
                    service_start_s=service_start - benchmark_started,
                    end_s=ended - benchmark_started,
                    queue_s=service_start - arrival,
                    latency_s=ended - arrival,
                    status=status,
                    error=error,
                    result_output=_json_safe_result(result),
                    result_preview=str(result or "").replace("\n", " ")[:500],
                )
            )

        async def user_session(
            user_id: int,
            user_plan: Sequence[WorkloadSpec],
        ) -> None:
            for request_id, workload in enumerate(user_plan, start=1):
                await execute_request(user_id, request_id, workload)

        tasks = [
            asyncio.create_task(user_session(user_id, user_plan))
            for user_id, user_plan in enumerate(request_plan, start=1)
        ]
        start_gate.set()
        await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - benchmark_started

        records.sort(key=lambda record: (record.user_id, record.request_id))
        summary = _summarize_records(records, wall_s, max_active)
        case_index = self.case_count + 1
        cold_start_included = case_index == 1
        zero_breakdown = {
            field: 0.0 for field in self.initialization_breakdown_s
        }
        report_metadata = dict(metadata)
        report_metadata["engine_session_id"] = self.session_id
        report = {
            "benchmark": "yigraph-native-workload-benchmark",
            "architecture": (
                "one long-lived AAGEngine shared across scale cases with "
                "request-scoped Scheduler/DAG contexts"
                if self.reuse_across_cases
                else "one shared AAGEngine with request-scoped Scheduler/DAG "
                "contexts and a shared ComputingEngine"
            ),
            "execution": execution,
            "graph_init_policy": self.graph_init_policy,
            "users": users,
            "requests_per_user": requests_per_user,
            "dataset": self.dataset,
            "dataset_type": self.dataset_type,
            # Cold start is included exactly once in a reused session. Later
            # reports use zeros and point to the same session ID.
            "initialization_s": self.initialization_s if cold_start_included else 0.0,
            "initialization_breakdown_s": (
                dict(self.initialization_breakdown_s)
                if cold_start_included
                else zero_breakdown
            ),
            "initialization_included": cold_start_included,
            "warmup_rounds": warmup_rounds,
            "warmup_s": warmup_s,
            "warmed_workloads": [workload.name for workload in workloads_to_warm]
            if warmup_rounds
            else [],
            "shutdown_error": None,
            "engine_session": {
                "session_id": self.session_id,
                "reuse_across_cases": self.reuse_across_cases,
                "case_index": case_index,
                "cold_start_included": cold_start_included,
                "shutdown": {"status": "pending", "error": None},
            },
            "metadata": report_metadata,
            "summary": summary,
            "records": [asdict(record) for record in records],
        }
        self.case_count = case_index
        self._reports.append((report, output_path))
        _write_report(report, output_path)
        return report

    async def close(self) -> str | None:
        if self.shutdown_attempted:
            return self.shutdown_error
        self.shutdown_attempted = True
        try:
            if self.engine is not None:
                await self.engine.shutdown()
        except BaseException as exc:
            self.shutdown_error = f"{type(exc).__name__}: {exc}"
        self.status = "closed_with_error" if self.shutdown_error else "closed"
        return self.shutdown_error

    def finalize_reports(self) -> None:
        """Persist the one final shutdown result into every case report."""
        shutdown_status = "error" if self.shutdown_error else "completed"
        for report, output_path in self._reports:
            report["shutdown_error"] = self.shutdown_error
            report["engine_session"]["shutdown"] = {
                "status": shutdown_status,
                "error": self.shutdown_error,
            }
            _write_report(report, output_path)


async def run_benchmark(
    *,
    request_plan: Sequence[Sequence[WorkloadSpec]],
    dataset: str,
    dataset_type: str,
    execution: str,
    timeout_s: float,
    warmup_rounds: int,
    output_path: Path,
    metadata: dict[str, Any],
    graph_init_policy: str = "per-step",
) -> dict[str, Any]:
    """Run one case with the historical one-engine-per-call lifecycle."""
    _validate_request_plan(request_plan, execution)
    initialize_pyg = any(
        workload.requires_pyg for user_plan in request_plan for workload in user_plan
    )
    session = BenchmarkEngineSession(
        dataset=dataset,
        dataset_type=dataset_type,
        graph_init_policy=graph_init_policy,
        initialize_pyg=initialize_pyg,
        reuse_across_cases=False,
    )
    report: dict[str, Any] | None = None
    try:
        await session.start()
        report = await session.run_case(
            request_plan=request_plan,
            execution=execution,
            timeout_s=timeout_s,
            warmup_rounds=warmup_rounds,
            output_path=output_path,
            metadata=metadata,
        )
    finally:
        await session.close()
        session.finalize_reports()
    if report is None:
        raise RuntimeError("Benchmark case did not produce a report")
    return report


def write_summary_csv(reports: Iterable[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "experiment",
        "workload",
        "repetition",
        "users",
        "requests_per_user",
        "execution",
        "requests",
        "successful",
        "failed",
        "success_rate",
        "wall_s",
        "throughput_requests_per_s",
        "successful_throughput_requests_per_s",
        "latency_mean_s",
        "latency_p50_s",
        "latency_p95_s",
        "latency_p99_s",
        "latency_max_s",
        "queue_mean_s",
        "queue_p95_s",
        "max_active_requests",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            summary = report["summary"]
            metadata = report.get("metadata", {})
            writer.writerow(
                {
                    "experiment": metadata.get("experiment"),
                    "workload": metadata.get("workload", "mixed"),
                    "repetition": metadata.get("repetition"),
                    "users": report["users"],
                    "requests_per_user": report["requests_per_user"],
                    "execution": report["execution"],
                    **{field: summary.get(field) for field in fields if field in summary},
                }
            )
