#!/usr/bin/env python3
"""Run the finite multi-user CPU/GPU experiment on one shared GPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = PROJECT_ROOT / ".venv/bin/python"
RUNNER = PROJECT_ROOT / "scripts/run_continuous_multi_user.py"
DEFAULT_ASSET_ROOT = Path(
    os.environ.get("YIGRAPH_EXPERIMENT_ASSETS", PROJECT_ROOT / ".experiment-assets")
).expanduser()
DEFAULT_ROOT = PROJECT_ROOT / "results/grouped-figure1-single-gpu"
DEFAULT_WORKLOAD = DEFAULT_ASSET_ROOT / "workload.json"
DEFAULT_SNAPSHOT = DEFAULT_ASSET_ROOT / "graph-snapshot"
DEFAULT_MODELS = DEFAULT_ASSET_ROOT / "ollama-models"
DEFAULT_NLTK_DATA = DEFAULT_ASSET_ROOT / "nltk"
DEFAULT_EMBED_MODEL = DEFAULT_ASSET_ROOT / "bge-large-en-v1.5"
DEFAULT_AMLSIM_GRAPH = DEFAULT_ASSET_ROOT / "amlsim-bankc" / "graph"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_PLANNER_NUM_PREDICT = 768
DEFAULT_HISTORY_NUM_PREDICT = 768
DEFAULT_FINAL_ANSWER_NUM_PREDICT = 512
DEFAULT_GPU_UUID = "auto"
DEFAULT_GPU_UUIDS: tuple[str, ...] = ()
STATIC_PLACEMENTS = {
    "cc": ("cpu", "cpu"),
    "cg": ("cpu", "cuda"),
    "gc": ("cuda", "cpu"),
    "gg": ("cuda", "cuda"),
}
FROZEN_SESSION_TYPES = ("A", "B", "C", "D")
TURNS_PER_SESSION = 3
FORMAL_REQUESTS_PER_USER = len(FROZEN_SESSION_TYPES) * TURNS_PER_SESSION


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    phase: str
    strategy: str
    users: int
    repeat: int
    requests_per_user: int
    pagerank_device: str
    betweenness_device: str
    agentic: bool
    gust: bool
    stagger_sessions: bool = False


@dataclass(frozen=True)
class GroupSpec:
    group_id: int
    cpus: tuple[int, ...]
    mps_percent: int
    nominal_sm_count: int
    ollama_port: int
    ollama_num_gpu: int
    assigned_gpu_uuids: tuple[str, ...] = ()
    llm_gpu_uuid: str = ""
    graph_gpu_uuid: str = ""
    idle_gpu_uuids: tuple[str, ...] = ()
    partition_kind: str = "MPS active-thread soft cap"


def _csv_ints(value: str) -> list[int]:
    result = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return result


def _csv_strings(value: str) -> list[str]:
    result = [part.strip() for part in value.split(",") if part.strip()]
    if not result:
        raise argparse.ArgumentTypeError("expected a comma-separated nonempty list")
    return result


def _num_gpu_map(value: str) -> dict[int, int]:
    result: dict[int, int] = {}
    for item in value.split(","):
        n_text, layers_text = item.split(":", 1)
        result[int(n_text)] = int(layers_text)
    if not result or any(n <= 0 or layers < 0 for n, layers in result.items()):
        raise argparse.ArgumentTypeError("num-gpu map must look like 1:999,2:999,4:0")
    return result


def _clean_environment() -> dict[str, str]:
    env = dict(os.environ)
    for name in (
        "ALL_PROXY",
        "all_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
    ):
        env.pop(name, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    # llama_index.legacy otherwise attempts an online NLTK download at import
    # time.  The frozen workspace already contains the required corpora.
    if DEFAULT_NLTK_DATA.is_dir():
        env["NLTK_DATA"] = str(DEFAULT_NLTK_DATA)
    return env


def _validate_figure1_workload(path: Path) -> None:
    """Ensure the finite batch is exactly A/B/C/D x three turns per user."""

    workload = json.loads(path.read_text(encoding="utf-8"))
    sessions = workload.get("sessions", [])
    if len(sessions) < len(FROZEN_SESSION_TYPES):
        raise ValueError("Figure 1 workload must contain at least four sessions")
    observed_types = tuple(str(item.get("user_type")) for item in sessions[:4])
    if observed_types != FROZEN_SESSION_TYPES:
        raise ValueError(
            f"first four Figure 1 sessions must be A/B/C/D, got {observed_types}"
        )
    for index, session in enumerate(sessions[:4]):
        turn_ids = [int(turn.get("turn_id", -1)) for turn in session.get("turns", [])]
        if turn_ids != [1, 2, 3]:
            raise ValueError(
                f"Figure 1 session {index} must contain turns 1,2,3, got {turn_ids}"
            )


def _parse_cpu_ids(value: str) -> set[int]:
    result: set[int] = set()
    for part in value.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            first_text, last_text = item.split("-", 1)
            first, last = int(first_text), int(last_text)
            if first < 0 or last < first:
                raise ValueError(f"invalid CPU range: {item}")
            result.update(range(first, last + 1))
        else:
            cpu = int(item)
            if cpu < 0:
                raise ValueError(f"invalid CPU id: {item}")
            result.add(cpu)
    if not result:
        raise ValueError("CPU id list is empty")
    return result


def _cpu_topology(cpu_spec: str = "auto") -> dict[int, tuple[int, ...]]:
    """Choose one allowed logical CPU for every physical core, grouped by socket."""

    allowed = set(os.sched_getaffinity(0))
    requested = allowed if cpu_spec == "auto" else _parse_cpu_ids(cpu_spec)
    unavailable = requested.difference(allowed)
    if unavailable:
        raise ValueError(f"requested CPUs are outside the process affinity: {sorted(unavailable)}")

    chosen: dict[tuple[int, int], int] = {}
    for cpu in sorted(requested):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            socket = int((topology / "physical_package_id").read_text().strip())
            core = int((topology / "core_id").read_text().strip())
        except (OSError, ValueError) as exception:
            raise RuntimeError(f"cannot read CPU topology for logical CPU {cpu}") from exception
        chosen.setdefault((socket, core), cpu)

    by_socket: dict[int, list[int]] = {}
    for (socket, _core), cpu in sorted(chosen.items()):
        by_socket.setdefault(socket, []).append(cpu)
    result = {socket: tuple(cpus) for socket, cpus in sorted(by_socket.items())}
    if not result:
        raise RuntimeError("no usable physical CPUs were discovered")
    return result


def _balanced_cpu_groups(
    users: int, socket_cpu_ids: dict[int, tuple[int, ...]]
) -> list[tuple[int, ...]]:
    """Split physical cores equally while giving every user cores from each socket."""

    if users not in {1, 2, 4}:
        raise ValueError("the frozen Figure 1 suite supports N=1,2,4")
    groups: list[list[int]] = [[] for _ in range(users)]
    for socket, values in sorted(socket_cpu_ids.items()):
        size, remainder = divmod(len(values), users)
        if remainder:
            raise ValueError(
                f"socket {socket} has {len(values)} physical cores, which cannot be "
                f"split equally across {users} users"
            )
        for index in range(users):
            groups[index].extend(values[index * size : (index + 1) * size])

    frozen = [tuple(group) for group in groups]
    flattened = [cpu for group in frozen for cpu in group]
    expected = sorted(cpu for values in socket_cpu_ids.values() for cpu in values)
    if sorted(flattened) != expected or len(flattened) != len(set(flattened)):
        raise AssertionError("CPU resource groups must be disjoint and cover the budget")
    if len({len(group) for group in frozen}) != 1:
        raise AssertionError("CPU resource groups must be equal-sized")
    return frozen


def _whole_gpu_cpu_groups(
    users: int, socket_cpu_ids: dict[int, tuple[int, ...]]
) -> list[tuple[int, ...]]:
    """Use the same topology-aware physical-core split in whole-GPU mode."""

    return _balanced_cpu_groups(users, socket_cpu_ids)


def _whole_gpu_assignments(
    users: int, gpu_uuids: list[str]
) -> list[tuple[str, ...]]:
    if len(gpu_uuids) != 4 or len(set(gpu_uuids)) != 4:
        raise ValueError("whole-gpu mode requires four distinct GPU UUIDs")
    if users == 1:
        return [tuple(gpu_uuids)]
    if users == 2:
        return [tuple(gpu_uuids[:2]), tuple(gpu_uuids[2:])]
    if users == 4:
        return [(gpu_uuid,) for gpu_uuid in gpu_uuids]
    raise ValueError("the frozen Figure 1 suite supports N=1,2,4")


def _cpuset(cpus: Iterable[int]) -> str:
    return ",".join(str(cpu) for cpu in cpus)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _http_json(port: int, endpoint: str) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}{endpoint}", timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_post_json(port: int, endpoint: str, payload: Any, timeout_s: float) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(request, timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8"))


def _preload_ollama_model(
    *, port: int, model: str, context_window: int, num_gpu: int, timeout_s: float
) -> dict[str, Any]:
    """Load one model replica before starting the next resource group.

    Four simultaneous Ollama GPU-discovery/load helpers can race under MPS on
    this host.  Sequential preloading is outside the measured batch and gives
    every group the same initialized state before the external start gate.
    """

    _http_post_json(
        port,
        "/api/generate",
        {
            "model": model,
            "prompt": "Reply READY.",
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "num_ctx": context_window,
                "num_gpu": num_gpu,
                "num_predict": 4,
                "temperature": 0,
            },
        },
        timeout_s,
    )
    status = _http_json(port, "/api/ps")
    _validate_ollama_residency(status, num_gpu)
    return status


def _wait_ollama(port: int, process: subprocess.Popen[Any], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Ollama on port {port} exited with {process.returncode}")
        try:
            _http_json(port, "/api/tags")
            return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"Ollama did not become ready on port {port}")


def _validate_ollama_residency(model_status: Any, requested_gpu_layers: int) -> None:
    """Reject Ollama's otherwise silent CUDA-to-CPU fallback.

    Ollama can keep serving when the llama-server child fails CUDA
    initialization.  That is useful operationally but invalid for a frozen
    placement experiment, so verify the loaded model reported by ``/api/ps``
    before opening the measurement gate.
    """

    models = model_status.get("models", []) if isinstance(model_status, dict) else []
    if not models:
        raise RuntimeError(f"Ollama /api/ps did not report a loaded model: {model_status!r}")
    model = models[0]
    size = int(model.get("size", 0) or 0)
    size_vram = int(model.get("size_vram", 0) or 0)
    if requested_gpu_layers > 0 and (size_vram <= 0 or size_vram < size):
        raise RuntimeError(
            "Ollama silently fell back from full GPU residency: "
            f"requested_num_gpu={requested_gpu_layers}, size={size}, size_vram={size_vram}"
        )
    if requested_gpu_layers == 0 and size_vram != 0:
        raise RuntimeError(
            "Ollama CPU-offload request did not take effect: "
            f"size={size}, size_vram={size_vram}"
        )


def _terminate_group(process: subprocess.Popen[Any], grace_s: float = 20.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def _descendants(root_pid: int) -> list[int]:
    completed = subprocess.run(
        ["ps", "-eo", "pid=,ppid="],
        check=True,
        capture_output=True,
        text=True,
    )
    children: dict[int, list[int]] = {}
    for line in completed.stdout.splitlines():
        pid_text, parent_text = line.split()
        children.setdefault(int(parent_text), []).append(int(pid_text))
    result: list[int] = []
    pending = list(children.get(root_pid, []))
    while pending:
        pid = pending.pop()
        result.append(pid)
        pending.extend(children.get(pid, []))
    return sorted(result)


class MpsRuntime:
    def __init__(self, root: Path, gpu_uuid: str) -> None:
        self.root = root
        self.gpu_uuid = gpu_uuid
        self.pipe_dir = Path(f"/tmp/yigraph-fig1-mps-{os.getpid()}")
        self.log_dir = root / "mps-logs"
        self.env = _clean_environment()
        self.env.update(
            {
                "CUDA_VISIBLE_DEVICES": gpu_uuid,
                "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir),
                "CUDA_MPS_LOG_DIRECTORY": str(self.log_dir),
            }
        )

    def start(self) -> None:
        if shutil.which("nvidia-cuda-mps-control") is None:
            raise RuntimeError("nvidia-cuda-mps-control is unavailable")
        if self.pipe_dir.exists():
            shutil.rmtree(self.pipe_dir)
        self.pipe_dir.mkdir(parents=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["nvidia-cuda-mps-control", "-d"],
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        )
        time.sleep(1)

    def status(self) -> str:
        result = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="get_server_list\n",
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def clients(self) -> str:
        result = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="ps\n",
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    def stop(self) -> None:
        subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="quit\n",
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )
        time.sleep(1)
        shutil.rmtree(self.pipe_dir, ignore_errors=True)


class WholeGpuRuntime:
    """Runtime facade for disjoint whole-GPU resource groups (MPS disabled)."""

    def __init__(self) -> None:
        self.env = _clean_environment()
        for name in (
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
        ):
            self.env.pop(name, None)

    def start(self) -> None:
        return None

    def status(self) -> str:
        return "disabled (whole-GPU mode)"

    def clients(self) -> str:
        return ""

    def stop(self) -> None:
        return None


def _placement_devices(name: str) -> tuple[str, str]:
    try:
        return STATIC_PLACEMENTS[name]
    except KeyError as exception:
        raise ValueError(f"unknown placement {name}") from exception


def _precheck_cases(users: list[int], requests: int) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    orders = {
        1: ["cc", "cg", "gc", "gg"],
        2: ["gg", "gc", "cg", "cc"],
        4: ["cg", "cc", "gg", "gc"],
    }
    for n in users:
        for placement in orders[n]:
            pr, bc = _placement_devices(placement)
            cases.append(
                CaseSpec(
                    case_id=f"precheck-static-{placement}-N{n}",
                    phase="precheck",
                    strategy=f"static-{placement}",
                    users=n,
                    repeat=0,
                    requests_per_user=requests,
                    pagerank_device=pr,
                    betweenness_device=bc,
                    agentic=False,
                    gust=False,
                )
            )
    return cases


def _precheck_confirmation_cases(
    root: Path, users: list[int], requests: int, close_fraction: float
) -> list[CaseSpec]:
    """Repeat the leading pair when the one-pass precheck cannot separate them."""

    cases: list[CaseSpec] = []
    for n in users:
        candidates: list[tuple[float, str]] = []
        for placement in STATIC_PLACEMENTS:
            path = root / "runs" / f"precheck-static-{placement}-N{n}" / "case_summary.json"
            summary = json.loads(path.read_text(encoding="utf-8"))
            candidates.append((float(summary["throughput_req_min"]), placement))
        candidates.sort(reverse=True)
        lead = candidates[0][0]
        runner_up = candidates[1][0]
        if lead <= 0 or (lead - runner_up) / lead > close_fraction:
            continue
        for _, placement in candidates[:2]:
            pr, bc = _placement_devices(placement)
            cases.append(
                CaseSpec(
                    case_id=f"precheck-confirm-static-{placement}-N{n}",
                    phase="precheck-confirm",
                    strategy=f"static-{placement}",
                    users=n,
                    repeat=1,
                    requests_per_user=requests,
                    pagerank_device=pr,
                    betweenness_device=bc,
                    agentic=False,
                    gust=False,
                )
            )
    return cases


def _formal_cases(
    users: list[int], repeats: int, selected: dict[int, str], requests: int
) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    rng = random.Random(42)
    for repeat in range(1, repeats + 1):
        batch: list[CaseSpec] = []
        for n in users:
            placement = selected[n]
            pr, bc = _placement_devices(placement)
            batch.extend(
                [
                    CaseSpec(
                        case_id=f"formal-best-static-r{repeat}-N{n}",
                        phase="formal",
                        strategy="best-static",
                        users=n,
                        repeat=repeat,
                        requests_per_user=requests,
                        pagerank_device=pr,
                        betweenness_device=bc,
                        agentic=False,
                        gust=False,
                    ),
                    CaseSpec(
                        case_id=f"formal-agentic-r{repeat}-N{n}",
                        phase="formal",
                        strategy="agentic",
                        users=n,
                        repeat=repeat,
                        requests_per_user=requests,
                        pagerank_device="auto",
                        betweenness_device="auto",
                        agentic=True,
                        gust=False,
                    ),
                    CaseSpec(
                        case_id=f"formal-gust-style-r{repeat}-N{n}",
                        phase="formal",
                        strategy="gust-style",
                        users=n,
                        repeat=repeat,
                        requests_per_user=requests,
                        pagerank_device=pr,
                        betweenness_device=bc,
                        agentic=False,
                        gust=True,
                    ),
                ]
            )
        rng.shuffle(batch)
        cases.extend(batch)
    return cases


def _smoke_case(
    requests: int,
    users: int = 2,
    strategy: str = "static",
    placement: str = "cg",
) -> CaseSpec:
    if strategy not in {"static", "agentic", "gust-style"}:
        raise ValueError(f"unknown smoke strategy {strategy}")
    pr, bc = _placement_devices(placement)
    if strategy == "agentic":
        pr, bc = "auto", "auto"
    return CaseSpec(
        case_id=f"smoke-{strategy}-{placement}-N{users}",
        phase="smoke",
        strategy=strategy if strategy != "static" else f"static-{placement}",
        users=users,
        repeat=0,
        requests_per_user=requests,
        pagerank_device=pr,
        betweenness_device=bc,
        agentic=strategy == "agentic",
        gust=strategy == "gust-style",
        stagger_sessions=True,
    )


def _case_summary(case: CaseSpec, case_dir: Path, groups: list[GroupSpec]) -> dict[str, Any]:
    records: list[dict[str, str]] = []
    for group in groups:
        path = case_dir / f"group-{group.group_id}" / "requests.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            records.extend(csv.DictReader(handle))
    if not records:
        raise RuntimeError(f"no request records for {case.case_id}")
    unique: dict[tuple[str, str, str], dict[str, str]] = {}
    for record in records:
        key = (record["client_slot_id"], record["session_id"], record["turn_id"])
        if key in unique:
            raise RuntimeError(f"duplicate Figure 1 request key in {case.case_id}: {key}")
        unique[key] = record
    records = list(unique.values())
    planned_count = case.users * case.requests_per_user
    if len(records) != planned_count:
        raise RuntimeError(
            f"{case.case_id} produced {len(records)} unique requests; expected {planned_count} "
            f"({case.requests_per_user} per user)"
        )
    first_submit = min(int(record["submit_timestamp_ns"]) for record in records)
    last_end = max(int(record["end_timestamp_ns"]) for record in records)
    batch_wall_s = (last_end - first_submit) / 1e9
    successes = [record for record in records if record["status"] == "success"]
    backends = sorted(
        {
            backend
            for record in records
            for backend in json.loads(record.get("actual_backends") or "[]")
        }
    )
    return {
        **asdict(case),
        "placement": (
            f"PR={case.pagerank_device};BC={case.betweenness_device}"
            if not case.agentic
            else "online"
        ),
        "success_count": len(successes),
        "total_count": len(records),
        "planned_request_count": planned_count,
        "request_identity": "client_slot_id + session_id + turn_id",
        "batch_wall_definition": "max(end_timestamp_ns) - min(submit_timestamp_ns)",
        "throughput_definition": "60 * successful unique requests / batch_wall_s",
        "plan_drift_count": sum(record["status"] == "plan_drift" for record in records),
        "batch_first_submit_timestamp_ns": first_submit,
        "batch_last_end_timestamp_ns": last_end,
        "batch_wall_s": batch_wall_s,
        "throughput_req_min": 60.0 * len(successes) / batch_wall_s,
        "latency_mean_s": (
            sum(float(record["latency_s"]) for record in successes) / len(successes)
            if successes
            else None
        ),
        "actual_backends": backends,
        "resource_mode": groups[0].partition_kind,
        "mps_soft_partition": groups[0].partition_kind.startswith("MPS"),
        "mps_percent_per_client": (
            groups[0].mps_percent
            if groups[0].partition_kind.startswith("MPS")
            else None
        ),
        "nominal_sm_per_client": groups[0].nominal_sm_count,
        "ollama_num_gpu": groups[0].ollama_num_gpu,
    }


def _nvidia_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return {"command": command, "rows": result.stdout.strip().splitlines()}


def _nvidia_inventory() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    inventory: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 5)]
        if len(parts) != 6:
            continue
        inventory.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "memory_total_mib": int(parts[3]),
                "driver_version": parts[4],
                "compute_capability": parts[5],
            }
        )
    if not inventory:
        raise RuntimeError("nvidia-smi did not report any GPU")
    return inventory


def _detect_sm_count(gpu_uuid: str) -> int:
    env = _clean_environment()
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    result = subprocess.run(
        [
            str(PYTHON),
            "-c",
            (
                "import torch; "
                "assert torch.cuda.is_available(), 'CUDA unavailable'; "
                "print(torch.cuda.get_device_properties(0).multi_processor_count)"
            ),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip().splitlines()[-1])


def _resolve_gpu_configuration(args: argparse.Namespace) -> list[dict[str, Any]]:
    inventory = _nvidia_inventory()
    by_uuid = {row["uuid"]: row for row in inventory}
    if args.resource_mode == "mps":
        if args.gpu_uuid == "auto":
            if len(inventory) != 1:
                raise ValueError(
                    "--gpu-uuid auto requires exactly one visible GPU; pass an explicit UUID"
                )
            args.gpu_uuid = inventory[0]["uuid"]
        if args.gpu_uuid not in by_uuid:
            raise ValueError(f"selected GPU is not visible: {args.gpu_uuid}")
        selected = [by_uuid[args.gpu_uuid]]
    else:
        if not args.gpu_uuids:
            if len(inventory) != 4:
                raise ValueError(
                    "whole-gpu auto selection requires exactly four visible GPUs"
                )
            args.gpu_uuids = [row["uuid"] for row in inventory]
        if len(args.gpu_uuids) != 4 or len(set(args.gpu_uuids)) != 4:
            raise ValueError("whole-gpu mode requires exactly four distinct GPU UUIDs")
        missing = [uuid for uuid in args.gpu_uuids if uuid not in by_uuid]
        if missing:
            raise ValueError(f"selected GPUs are not visible: {missing}")
        selected = [by_uuid[uuid] for uuid in args.gpu_uuids]

    compute_caps = {row["compute_capability"] for row in selected}
    if len(compute_caps) != 1:
        raise ValueError(f"selected GPUs have different compute capabilities: {compute_caps}")
    detected_arch = next(iter(compute_caps)).replace(".", "")
    configured_arch = os.environ.get("YIGRAPH_CUDA_ARCH")
    if configured_arch and configured_arch != detected_arch:
        raise ValueError(
            f"YIGRAPH_CUDA_ARCH={configured_arch} does not match GPU architecture {detected_arch}"
        )
    os.environ["YIGRAPH_CUDA_ARCH"] = detected_arch
    if args.physical_sm_count <= 0:
        args.physical_sm_count = _detect_sm_count(selected[0]["uuid"])
    return selected


def _nvidia_compute_apps() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    rows: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) != 4:
            continue
        rows.append(
            {
                "gpu_uuid": parts[0],
                "pid": int(parts[1]),
                "process_name": parts[2],
                "used_memory_mib": int(parts[3]),
            }
        )
    return rows


def _assert_gpus_idle(gpu_uuids: list[str]) -> None:
    busy = [
        row for row in _nvidia_compute_apps() if row["gpu_uuid"] in set(gpu_uuids)
    ]
    if busy:
        raise RuntimeError(
            "Figure 1 requires all assigned GPUs to be free before each case; "
            f"found compute clients: {busy}"
        )


def _run_case(
    case: CaseSpec,
    *,
    root: Path,
    runtime: MpsRuntime | WholeGpuRuntime,
    args: argparse.Namespace,
    num_gpu_by_n: dict[int, int],
) -> dict[str, Any]:
    case_dir = root / "runs" / case.case_id
    summary_path = case_dir / "case_summary.json"
    if summary_path.exists():
        print(f"[skip complete] {case.case_id}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if case_dir.exists():
        invalid = case_dir.with_name(case_dir.name + f"-invalid-{int(time.time())}")
        case_dir.rename(invalid)
    case_dir.mkdir(parents=True)
    (case_dir / "console").mkdir()
    (case_dir / "coordination").mkdir()
    gate_file = case_dir / "coordination/start-gate.json"

    assigned_gpu_uuids = (
        list(args.gpu_uuids)
        if args.resource_mode == "whole-gpu"
        else [args.gpu_uuid]
    )
    _assert_gpus_idle(assigned_gpu_uuids)
    if args.resource_mode == "whole-gpu":
        cpus_by_group = _whole_gpu_cpu_groups(case.users, args.cpu_topology)
        gpu_assignments = _whole_gpu_assignments(case.users, args.gpu_uuids)
        groups = []
        for index, (cpus, assigned) in enumerate(
            zip(cpus_by_group, gpu_assignments, strict=True)
        ):
            llm_gpu = assigned[0]
            graph_gpu = assigned[1] if len(assigned) > 1 else assigned[0]
            groups.append(
                GroupSpec(
                    group_id=index,
                    cpus=cpus,
                    mps_percent=100,
                    nominal_sm_count=args.physical_sm_count,
                    ollama_port=args.base_ollama_port + case.users * 10 + index,
                    ollama_num_gpu=num_gpu_by_n[case.users],
                    assigned_gpu_uuids=assigned,
                    llm_gpu_uuid=llm_gpu,
                    graph_gpu_uuid=graph_gpu,
                    idle_gpu_uuids=tuple(
                        gpu for gpu in assigned if gpu not in {llm_gpu, graph_gpu}
                    ),
                    partition_kind="exclusive whole GPU; MPS disabled",
                )
            )
    else:
        cpus_by_group = _balanced_cpu_groups(case.users, args.cpu_topology)
        percent = 100 // case.users
        groups = [
            GroupSpec(
                group_id=index,
                cpus=cpus,
                mps_percent=percent,
                nominal_sm_count=args.physical_sm_count * percent // 100,
                ollama_port=args.base_ollama_port + case.users * 10 + index,
                ollama_num_gpu=num_gpu_by_n[case.users],
                assigned_gpu_uuids=(args.gpu_uuid,),
                llm_gpu_uuid=args.gpu_uuid,
                graph_gpu_uuid=args.gpu_uuid,
                partition_kind="MPS active-thread soft cap",
            )
            for index, cpus in enumerate(cpus_by_group)
        ]
    _write_json(case_dir / "case_config.json", {"case": asdict(case), "groups": [asdict(g) for g in groups]})

    ollama_processes: list[subprocess.Popen[Any]] = []
    graph_processes: list[subprocess.Popen[Any]] = []
    open_logs: list[Any] = []
    ready_files: list[Path] = []
    preloaded_model_status: dict[int, dict[str, Any]] = {}
    try:
        print(f"[start] {case.case_id}", flush=True)
        for group in groups:
            env = dict(runtime.env)
            env.update(
                {
                    "CUDA_VISIBLE_DEVICES": group.llm_gpu_uuid,
                    "OLLAMA_VULKAN": "false",
                    "OLLAMA_LLM_LIBRARY": "cuda_v12",
                    "OLLAMA_HOST": f"127.0.0.1:{group.ollama_port}",
                    "OLLAMA_MODELS": str(args.models),
                    "OLLAMA_NUM_PARALLEL": "1",
                    "OLLAMA_MAX_LOADED_MODELS": "1",
                    "OLLAMA_KEEP_ALIVE": "-1",
                    "OLLAMA_FLASH_ATTENTION": "1",
                }
            )
            if args.resource_mode == "mps":
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(group.mps_percent)
            log = (case_dir / "console" / f"ollama-group-{group.group_id}.log").open(
                "w", encoding="utf-8"
            )
            open_logs.append(log)
            process = subprocess.Popen(
                [
                    "taskset",
                    "-c",
                    _cpuset(group.cpus),
                    "/usr/local/bin/ollama",
                    "serve",
                ],
                cwd=PROJECT_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            ollama_processes.append(process)
            _wait_ollama(group.ollama_port, process, args.service_start_timeout)
            preloaded_model_status[group.group_id] = _preload_ollama_model(
                port=group.ollama_port,
                model=args.model,
                context_window=args.context_window,
                num_gpu=group.ollama_num_gpu,
                timeout_s=args.request_timeout,
            )

        for group in groups:
            group_dir = case_dir / f"group-{group.group_id}"
            ready_file = case_dir / "coordination" / f"group-{group.group_id}.ready.json"
            ready_files.append(ready_file)
            env = dict(runtime.env)
            env["CUDA_VISIBLE_DEVICES"] = group.graph_gpu_uuid
            if args.resource_mode == "mps":
                env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(group.mps_percent)
            session_start = group.group_id if case.stagger_sessions else 0
            command = [
                "taskset",
                "-c",
                _cpuset(group.cpus),
                str(PYTHON),
                str(RUNNER),
                "--output-dir",
                str(group_dir),
                "--run-id",
                f"{case.case_id}-g{group.group_id}",
                "--workload",
                str(args.workload),
                "--users",
                "1",
                "--reported-users",
                str(case.users),
                "--client-slot-id-offset",
                str(group.group_id),
                "--resource-group-id",
                f"user-{group.group_id}",
                "--measurement-seconds",
                "1",
                "--validation-requests-per-client",
                str(case.requests_per_user),
                "--request-timeout",
                str(args.request_timeout),
                "--tracking-timeout",
                str(args.request_timeout),
                "--cpu-budget",
                str(len(group.cpus)),
                "--cpu-workers",
                "1",
                "--threads",
                str(len(group.cpus)),
                "--gpu-workers",
                "2",
                "--llm-max-concurrency",
                "1",
                "--dag-concurrency",
                "2",
                "--native-mode",
                "auto",
                "--pagerank-device",
                case.pagerank_device,
                "--betweenness-device",
                case.betweenness_device,
                "--hetero-scheduler",
                "agentic" if case.agentic else "off",
                "--gust" if case.gust else "--no-gust",
                "--graph-physical-gpu",
                group.graph_gpu_uuid,
                "--llm-physical-gpu",
                group.llm_gpu_uuid,
                "--graph-vram-budget-gb",
                str(
                    args.graph_vram_budget_gb
                    if args.resource_mode == "whole-gpu"
                    else args.graph_vram_budget_gb / case.users
                ),
                "--session-start-index",
                str(session_start),
                "--top-k",
                "10",
                "--betweenness-k",
                "512",
                "--model",
                args.model,
                "--embed-model",
                str(args.embed_model),
                "--amlsim-accounts",
                str(args.amlsim_accounts),
                "--amlsim-transactions",
                str(args.amlsim_transactions),
                "--ollama-port",
                str(group.ollama_port),
                "--ollama-num-gpu",
                str(group.ollama_num_gpu),
                "--ollama-context-window",
                str(args.context_window),
                "--no-ollama-thinking",
                "--planner-num-predict",
                str(args.planner_num_predict),
                "--history-num-predict",
                str(args.history_num_predict),
                "--final-answer-num-predict",
                str(args.final_answer_num_predict),
                "--amlsim-scale-factor",
                "100",
                "--amlsim-degree-multiplier",
                "2",
                "--sample-interval",
                str(args.sample_interval),
                "--gpu-index",
                "0",
                "--networkx-transport",
                "inprocess",
                "--graph-snapshot-dir",
                str(args.snapshot),
                "--seed",
                "42",
                "--omp-proc-bind",
                "--external-ready-file",
                str(ready_file),
                "--external-start-gate-file",
                str(gate_file),
                "--external-gate-timeout",
                str(args.gate_timeout),
            ]
            log = (case_dir / "console" / f"graph-group-{group.group_id}.log").open(
                "w", encoding="utf-8"
            )
            open_logs.append(log)
            graph_processes.append(
                subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )

        deadline = time.monotonic() + args.gate_timeout
        while not all(path.exists() for path in ready_files):
            for process in graph_processes:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"group runner exited before gate with {process.returncode}"
                    )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"resource groups did not reach gate for {case.case_id}")
            time.sleep(0.5)

        proof: list[dict[str, Any]] = []
        for group, ready_file, ollama_process, graph_process in zip(
            groups, ready_files, ollama_processes, graph_processes, strict=True
        ):
            ready = json.loads(ready_file.read_text(encoding="utf-8"))
            try:
                model_status = _http_json(group.ollama_port, "/api/ps")
            except Exception as exception:
                model_status = {"error": str(exception)}
            _validate_ollama_residency(model_status, group.ollama_num_gpu)
            proof.append(
                {
                    **asdict(group),
                    "gpu_uuid": group.graph_gpu_uuid,
                    "partition_kind": group.partition_kind,
                    "ollama_server_pid": ollama_process.pid,
                    "ollama_descendant_pids": _descendants(ollama_process.pid),
                    "graph_process_pid": graph_process.pid,
                    "graph_process_affinity": sorted(os.sched_getaffinity(graph_process.pid)),
                    "runner_ready": ready,
                    "ollama_api_ps_after_sequential_preload": preloaded_model_status[
                        group.group_id
                    ],
                    "ollama_api_ps": model_status,
                }
            )
        _write_json(
            case_dir / "resource_group_proof.json",
            {
                "groups": proof,
                "mps_server_status": runtime.status(),
                "mps_clients": runtime.clients(),
                "resource_mode": args.resource_mode,
                "nvidia_smi_before_gate": _nvidia_snapshot(),
            },
        )
        _write_json(gate_file, {"opened_timestamp_ns": time.time_ns()})

        deadline = time.monotonic() + args.case_timeout
        while any(process.poll() is None for process in graph_processes):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"case timeout: {case.case_id}")
            time.sleep(1)
        failed = [process.returncode for process in graph_processes if process.returncode != 0]
        if failed:
            raise RuntimeError(f"group runner failures for {case.case_id}: {failed}")
        summary = _case_summary(case, case_dir, groups)
        summary["nvidia_smi_after_case"] = _nvidia_snapshot()
        _write_json(summary_path, summary)
        print(
            f"[done] {case.case_id}: {summary['success_count']}/{summary['total_count']} "
            f"{summary['throughput_req_min']:.3f} req/min",
            flush=True,
        )
        return summary
    finally:
        for process in graph_processes:
            _terminate_group(process)
        for process in ollama_processes:
            _terminate_group(process)
        for handle in open_logs:
            handle.close()


def _select_precheck(root: Path, users: list[int]) -> dict[int, str]:
    selected: dict[int, str] = {}
    rows: list[dict[str, Any]] = []
    for n in users:
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for placement in STATIC_PLACEMENTS:
            paths = [
                root / "runs" / f"precheck-static-{placement}-N{n}" / "case_summary.json",
                root / "runs" / f"precheck-confirm-static-{placement}-N{n}" / "case_summary.json",
            ]
            summaries = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in paths
                if path.exists()
            ]
            if not summaries:
                raise FileNotFoundError(paths[0])
            throughput = sum(float(item["throughput_req_min"]) for item in summaries) / len(summaries)
            summary = summaries[0]
            summary["precheck_repeats"] = len(summaries)
            summary["throughput_samples_req_min"] = [
                float(item["throughput_req_min"]) for item in summaries
            ]
            candidates.append((throughput, placement, summary))
        candidates.sort(reverse=True)
        selected[n] = candidates[0][1]
        for throughput, placement, summary in candidates:
            rows.append(
                {
                    "N": n,
                    "placement": placement,
                    "throughput_req_min": throughput,
                    "batch_wall_s": summary["batch_wall_s"],
                    "success_count": summary["success_count"],
                    "total_count": summary["total_count"],
                    "precheck_repeats": summary["precheck_repeats"],
                    "throughput_samples_req_min": json.dumps(
                        summary["throughput_samples_req_min"]
                    ),
                    "selected": placement == selected[n],
                }
            )
    _write_json(root / "selected_static.json", {str(k): v for k, v in selected.items()})
    with (root / "precheck_static.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return selected


def _git_state() -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "diff", "--binary"], cwd=PROJECT_ROOT, capture_output=True
    ).stdout
    return {"head": head, "tracked_diff_sha256": hashlib.sha256(diff).hexdigest()}


def _ollama_model_artifact(models: Path, model: str) -> dict[str, Any]:
    """Resolve immutable model provenance behind a human-readable Ollama tag."""

    name, separator, tag = model.partition(":")
    if not separator:
        tag = "latest"
    manifest_candidates = (
        models / "manifests-v2" / "ollama.com" / "library" / name / tag,
        models / "manifests" / "registry.ollama.ai" / "library" / name / tag,
    )
    manifest_path = next(
        (candidate for candidate in manifest_candidates if candidate.is_file()),
        manifest_candidates[0],
    )
    result: dict[str, Any] = {
        "tag": model,
        "manifest_path": str(manifest_path),
        "resolved": False,
    }
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        result["resolved"] = True
        result["manifest_blob"] = str(manifest_path.resolve())
        result["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        result["runner"] = manifest.get("runner")
        result["format"] = manifest.get("format")
        model_layer = next(
            layer
            for layer in manifest.get("layers", [])
            if layer.get("mediaType") == "application/vnd.ollama.image.model"
        )
        digest = str(model_layer["digest"])
        result["model_digest"] = digest
        result["model_size_bytes"] = int(model_layer.get("size") or 0)
        metadata_path = models / "metadata" / f"sha256-{digest.split(':', 1)[1]}.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        kv = metadata.get("kv", {})
        result["metadata_path"] = str(metadata_path)
        result["artifact_name"] = kv.get("general.name")
        result["artifact_finetune"] = kv.get("general.finetune")
        result["parameter_count"] = kv.get("general.parameter_count")
        result["size_label"] = kv.get("general.size_label")
        result["file_type"] = kv.get("general.file_type")
        result["ollama_artifact_version"] = metadata.get("ollama_version")
    except Exception as exception:
        result["error"] = f"{type(exception).__name__}: {exception}"
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--stage",
        choices=("check", "select", "run"),
        required=True,
        help="check the setup, select a static placement, or run the measured cases",
    )
    parser.add_argument("--users", type=_csv_ints, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-requests", type=int, default=3)
    parser.add_argument("--check-users", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument(
        "--check-strategy",
        choices=("static", "agentic", "gust-style"),
        default="static",
    )
    parser.add_argument(
        "--check-placement", choices=tuple(STATIC_PLACEMENTS), default="cg"
    )
    parser.add_argument("--selection-requests", type=int, default=FORMAL_REQUESTS_PER_USER)
    parser.add_argument("--close-candidate-fraction", type=float, default=0.05)
    parser.add_argument("--run-requests", type=int, default=FORMAL_REQUESTS_PER_USER)
    parser.add_argument(
        "--resource-mode", choices=("mps", "whole-gpu"), default="mps"
    )
    parser.add_argument("--gpu-uuid", default=DEFAULT_GPU_UUID)
    parser.add_argument(
        "--gpu-uuids", type=_csv_strings, default=list(DEFAULT_GPU_UUIDS)
    )
    parser.add_argument(
        "--physical-sm-count",
        type=int,
        default=0,
        help="zero auto-detects the selected GPU's SM count with PyTorch",
    )
    parser.add_argument(
        "--cpu-ids",
        default="auto",
        help=(
            "one hardware thread per physical core is selected automatically from "
            "the current affinity; alternatively pass a list such as 0-47"
        ),
    )
    parser.add_argument("--workload", type=Path, default=DEFAULT_WORKLOAD)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--embed-model", type=Path, default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--amlsim-accounts",
        type=Path,
        default=DEFAULT_AMLSIM_GRAPH / "accounts.csv",
    )
    parser.add_argument(
        "--amlsim-transactions",
        type=Path,
        default=DEFAULT_AMLSIM_GRAPH / "transactions.csv",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-ollama-port", type=int, default=11500)
    # The measured A/B/C/D calls fit in 8K.  Keeping the old 32K default would
    # allocate a 4.5-GiB KV cache per qwen3:4b replica and force N=4 into CPU
    # offload on the 24-GiB A5000, changing the experiment instead of merely
    # partitioning the fixed device.  This value is frozen for every N.
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument(
        "--planner-num-predict", type=int, default=DEFAULT_PLANNER_NUM_PREDICT
    )
    parser.add_argument(
        "--history-num-predict", type=int, default=DEFAULT_HISTORY_NUM_PREDICT
    )
    parser.add_argument(
        "--final-answer-num-predict",
        type=int,
        default=DEFAULT_FINAL_ANSWER_NUM_PREDICT,
    )
    parser.add_argument("--graph-vram-budget-gb", type=float, default=4.0)
    parser.add_argument(
        "--ollama-num-gpu-map", type=_num_gpu_map, default={1: 999, 2: 999, 4: 999}
    )
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--service-start-timeout", type=float, default=120.0)
    parser.add_argument("--gate-timeout", type=float, default=3600.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--case-timeout", type=float, default=10800.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for path in (
        args.workload,
        args.snapshot / "manifest.json",
        args.models,
        args.embed_model,
        args.amlsim_accounts,
        args.amlsim_transactions,
    ):
        if not path.exists():
            raise SystemExit(f"missing required input: {path}")
    if any(n not in {1, 2, 4} for n in args.users):
        raise SystemExit("Figure 1 users must be drawn from 1,2,4")
    if any(n not in args.ollama_num_gpu_map for n in args.users):
        raise SystemExit("ollama-num-gpu-map is missing a requested N")
    try:
        args.cpu_topology = _cpu_topology(args.cpu_ids)
        selected_gpu_inventory = _resolve_gpu_configuration(args)
        for n in args.users:
            _balanced_cpu_groups(n, args.cpu_topology)
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exception:
        raise SystemExit(f"resource discovery failed: {exception}") from exception
    if min(
        args.planner_num_predict,
        args.history_num_predict,
        args.final_answer_num_predict,
    ) <= 0:
        raise SystemExit("all LLM generation budgets must be positive")
    if args.selection_requests != FORMAL_REQUESTS_PER_USER:
        raise SystemExit(
            f"static selection is frozen at {FORMAL_REQUESTS_PER_USER} requests per user"
        )
    if args.run_requests != FORMAL_REQUESTS_PER_USER:
        raise SystemExit(
            f"measured runs are frozen at {FORMAL_REQUESTS_PER_USER} requests per user"
        )
    _validate_figure1_workload(args.workload)

    manifest = {
        "experiment": "Introduction Figure 1 per-user CPU/GPU resource groups",
        "resource_mode": args.resource_mode,
        "gpu_uuid": args.gpu_uuid if args.resource_mode == "mps" else None,
        "gpu_uuids": args.gpu_uuids if args.resource_mode == "whole-gpu" else [args.gpu_uuid],
        "gpu_partition": (
            "exclusive whole GPUs; MPS disabled"
            if args.resource_mode == "whole-gpu"
            else (
                "MPS active-thread percentage soft cap per CUDA client; "
                "MIG is not enabled and GPU memory is not hard-partitioned"
            )
        ),
        "nvidia_smi_at_manifest": _nvidia_snapshot(),
        "selected_gpu_inventory": selected_gpu_inventory,
        "cuda_arch": os.environ["YIGRAPH_CUDA_ARCH"],
        "physical_sm_count": args.physical_sm_count,
        "cpu_selection": args.cpu_ids,
        "cpu_topology": {
            str(socket): list(cpus) for socket, cpus in args.cpu_topology.items()
        },
        "cpu_physical_budget": sorted(
            cpu for cpus in args.cpu_topology.values() for cpu in cpus
        ),
        "cpu_groups": {
            str(n): [
                list(group)
                for group in (
                    _whole_gpu_cpu_groups(n, args.cpu_topology)
                    if args.resource_mode == "whole-gpu"
                    else _balanced_cpu_groups(n, args.cpu_topology)
                )
            ]
            for n in args.users
        },
        "gpu_groups": (
            {
                str(n): [list(group) for group in _whole_gpu_assignments(n, args.gpu_uuids)]
                for n in args.users
            }
            if args.resource_mode == "whole-gpu"
            else {str(n): [[args.gpu_uuid] for _ in range(n)] for n in args.users}
        ),
        "mps_percent": (
            None
            if args.resource_mode == "whole-gpu"
            else {str(n): 100 // n for n in args.users}
        ),
        "nominal_sm_per_client": {
            str(n): (
                args.physical_sm_count
                if args.resource_mode == "whole-gpu"
                else args.physical_sm_count * (100 // n) // 100
            )
            for n in args.users
        },
        "ollama_num_gpu_by_N": args.ollama_num_gpu_map,
        "ollama_instances_per_N": {str(n): n for n in args.users},
        "ollama_parallelism_per_instance": 1,
        "model": args.model,
        "model_artifact": _ollama_model_artifact(args.models, args.model),
        "context_window": args.context_window,
        "planner_num_predict": args.planner_num_predict,
        "history_num_predict": args.history_num_predict,
        "final_answer_num_predict": args.final_answer_num_predict,
        "workload": str(args.workload.resolve()),
        "embedding_model": str(args.embed_model.resolve()),
        "amlsim_accounts": str(args.amlsim_accounts.resolve()),
        "amlsim_transactions": str(args.amlsim_transactions.resolve()),
        "workload_unit": "one natural-language question through complete answer",
        "formal_requests_per_user": FORMAL_REQUESTS_PER_USER,
        "formal_sessions_per_user": len(FROZEN_SESSION_TYPES),
        "turns_per_session": TURNS_PER_SESSION,
        "formal_session_order": list(FROZEN_SESSION_TYPES),
        "history_policy": "retain within each three-turn session; reset between sessions",
        "planned_formal_requests_by_N": {
            str(n): n * FORMAL_REQUESTS_PER_USER for n in args.users
        },
        "throughput_definition": (
            "60 * all successful formal requests / "
            "(last formal end - first formal submit)"
        ),
        "snapshot": str(args.snapshot.resolve()),
        "git": _git_state(),
    }
    _write_json(root / "manifest.json", manifest)

    if args.stage == "check":
        cases = [
            _smoke_case(
                args.check_requests,
                args.check_users,
                args.check_strategy,
                args.check_placement,
            )
        ]
    elif args.stage == "select":
        cases = _precheck_cases(args.users, args.selection_requests)
    else:
        selected_path = root / "selected_static.json"
        if not selected_path.exists():
            raise SystemExit(f"run --stage select first: {selected_path}")
        selected = {
            int(key): value
            for key, value in json.loads(selected_path.read_text(encoding="utf-8")).items()
        }
        cases = _formal_cases(
            args.users, args.repeats, selected, args.run_requests
        )

    runtime: MpsRuntime | WholeGpuRuntime
    runtime = (
        WholeGpuRuntime()
        if args.resource_mode == "whole-gpu"
        else MpsRuntime(root / "runtime", args.gpu_uuid)
    )
    summaries: list[dict[str, Any]] = []
    for case in cases:
        runtime.start()
        try:
            summaries.append(
                _run_case(
                    case,
                    root=root,
                    runtime=runtime,
                    args=args,
                    num_gpu_by_n=args.ollama_num_gpu_map,
                )
            )
        finally:
            runtime.stop()
    if args.stage == "select":
        confirmations = _precheck_confirmation_cases(
            root,
            args.users,
            args.selection_requests,
            args.close_candidate_fraction,
        )
        for case in confirmations:
            runtime.start()
            try:
                summaries.append(
                    _run_case(
                        case,
                        root=root,
                        runtime=runtime,
                        args=args,
                        num_gpu_by_n=args.ollama_num_gpu_map,
                    )
                )
            finally:
                runtime.stop()
    if args.stage == "select":
        selected = _select_precheck(root, args.users)
        print(f"selected static placements: {selected}", flush=True)
    _write_json(root / f"{args.stage}_completed.json", summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
