#!/usr/bin/env python3
"""Low-overhead host, process-tree, and NVIDIA GPU resource sampler.

The monitor is intentionally independent of the YiGraph benchmark harness.  It
writes one nested JSONL record and one flattened CSV row per sampling interval,
plus a metadata sidecar describing the physical/logical GPU mapping.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    import psutil
except ImportError:  # pragma: no cover - handled with a clear CLI error
    psutil = None  # type: ignore[assignment]


SCHEMA_VERSION = 1
MIB = 1024 * 1024
CSV_FIELDS = [
    "schema_version",
    "sequence",
    "timestamp_utc",
    "elapsed_s",
    "host_cpu_percent",
    "logical_cpu_percent_json",
    "host_cpu_count_logical",
    "host_cpu_count_physical",
    "host_load_1m",
    "host_load_5m",
    "host_load_15m",
    "host_memory_total_bytes",
    "host_memory_available_bytes",
    "host_memory_used_bytes",
    "host_memory_percent",
    "root_pid",
    "process_tree_exists",
    "process_count",
    "process_tree_cpu_percent",
    "process_tree_cpu_percent_of_machine",
    "process_tree_user_cpu_s",
    "process_tree_system_cpu_s",
    "process_tree_rss_bytes",
    "process_tree_thread_count",
    "process_tree_error",
    "gpu_backend",
    "gpu_count",
    "gpu_utilization_mean_percent",
    "gpu_memory_used_total_mib",
    "gpu_compute_process_count",
    "gpu_error",
    "cuda_visible_devices",
    "logical_gpu_map_json",
    "processes_json",
    "gpus_json",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _decoded(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _number(value: Any, cast: type[int] | type[float]) -> int | float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"n/a", "na", "not supported", "[not supported]"}:
        return None
    try:
        return cast(float(text))
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_mean(values: Iterable[int | float | None]) -> float | None:
    numeric = [float(value) for value in values if value is not None]
    return sum(numeric) / len(numeric) if numeric else None


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class GpuBackend:
    """Small common interface implemented by NVML and nvidia-smi backends."""

    name = "none"

    def inventory(self) -> list[dict[str, Any]]:
        return []

    def sample(self) -> list[dict[str, Any]]:
        return []

    def close(self) -> None:
        return None


class NvmlGpuBackend(GpuBackend):
    name = "pynvml"

    def __init__(self) -> None:
        import pynvml as nvml

        self.nvml = nvml
        self.nvml.nvmlInit()
        self.device_count = int(self.nvml.nvmlDeviceGetCount())
        self._inventory = [self._device_inventory(index) for index in range(self.device_count)]

    def _call(self, function_name: str, handle: Any) -> Any:
        function = getattr(self.nvml, function_name, None)
        if function is None:
            return None
        try:
            return function(handle)
        except Exception:
            return None

    def _device_inventory(self, index: int) -> dict[str, Any]:
        handle = self.nvml.nvmlDeviceGetHandleByIndex(index)
        memory = self.nvml.nvmlDeviceGetMemoryInfo(handle)
        pci = self._call("nvmlDeviceGetPciInfo", handle)
        return {
            "physical_index": index,
            "uuid": _decoded(self.nvml.nvmlDeviceGetUUID(handle)),
            "name": _decoded(self.nvml.nvmlDeviceGetName(handle)),
            "pci_bus_id": _decoded(getattr(pci, "busId", "")) if pci else None,
            "memory_total_mib": float(memory.total) / MIB,
        }

    def inventory(self) -> list[dict[str, Any]]:
        return [dict(device) for device in self._inventory]

    def _compute_processes(self, handle: Any) -> list[dict[str, Any]]:
        getter = getattr(self.nvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
        getter = getter or getattr(
            self.nvml, "nvmlDeviceGetComputeRunningProcesses_v2", None
        )
        getter = getter or getattr(
            self.nvml, "nvmlDeviceGetComputeRunningProcesses", None
        )
        if getter is None:
            return []
        try:
            raw_processes = getter(handle)
        except Exception:
            return []

        processes: list[dict[str, Any]] = []
        for process in raw_processes:
            pid = int(process.pid)
            used_bytes = getattr(process, "usedGpuMemory", None)
            if not isinstance(used_bytes, int) or used_bytes < 0 or used_bytes >= 2**60:
                used_memory_mib = None
            else:
                used_memory_mib = float(used_bytes) / MIB
            name = None
            if psutil is not None:
                try:
                    name = psutil.Process(pid).name()
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
            processes.append(
                {
                    "pid": pid,
                    "process_name": name,
                    "used_memory_mib": used_memory_mib,
                }
            )
        return processes

    def sample(self) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        compute_mode_names = {
            getattr(self.nvml, "NVML_COMPUTEMODE_DEFAULT", 0): "Default",
            getattr(self.nvml, "NVML_COMPUTEMODE_EXCLUSIVE_THREAD", 1): "ExclusiveThread",
            getattr(self.nvml, "NVML_COMPUTEMODE_PROHIBITED", 2): "Prohibited",
            getattr(self.nvml, "NVML_COMPUTEMODE_EXCLUSIVE_PROCESS", 3): "ExclusiveProcess",
        }
        for static in self._inventory:
            index = int(static["physical_index"])
            handle = self.nvml.nvmlDeviceGetHandleByIndex(index)
            sample = dict(static)
            try:
                utilization = self.nvml.nvmlDeviceGetUtilizationRates(handle)
                memory = self.nvml.nvmlDeviceGetMemoryInfo(handle)
                power_mw = self._call("nvmlDeviceGetPowerUsage", handle)
                temperature = self._call("nvmlDeviceGetTemperature", handle)
                if temperature is None:
                    try:
                        temperature = self.nvml.nvmlDeviceGetTemperature(
                            handle, self.nvml.NVML_TEMPERATURE_GPU
                        )
                    except Exception:
                        temperature = None
                pstate = self._call("nvmlDeviceGetPerformanceState", handle)
                compute_mode = self._call("nvmlDeviceGetComputeMode", handle)
                sample.update(
                    {
                        "utilization_gpu_percent": float(utilization.gpu),
                        "utilization_memory_percent": float(utilization.memory),
                        "memory_total_mib": float(memory.total) / MIB,
                        "memory_used_mib": float(memory.used) / MIB,
                        "memory_free_mib": float(memory.free) / MIB,
                        "power_w": float(power_mw) / 1000 if power_mw is not None else None,
                        "temperature_c": float(temperature) if temperature is not None else None,
                        "performance_state": f"P{pstate}" if pstate is not None else None,
                        "compute_mode": compute_mode_names.get(compute_mode, str(compute_mode)),
                        "compute_processes": self._compute_processes(handle),
                        "error": None,
                    }
                )
            except Exception as exc:
                sample.update({"compute_processes": [], "error": str(exc)})
            samples.append(sample)
        return samples

    def close(self) -> None:
        try:
            self.nvml.nvmlShutdown()
        except Exception:
            pass


class NvidiaSmiGpuBackend(GpuBackend):
    name = "nvidia-smi"
    GPU_FIELDS = [
        "index",
        "uuid",
        "name",
        "pci.bus_id",
        "utilization.gpu",
        "utilization.memory",
        "memory.total",
        "memory.used",
        "memory.free",
        "power.draw",
        "temperature.gpu",
        "pstate",
        "compute_mode",
    ]
    PROCESS_FIELDS = ["gpu_uuid", "pid", "process_name", "used_gpu_memory"]

    def __init__(self) -> None:
        binary = shutil.which("nvidia-smi")
        if binary is None:
            raise RuntimeError("nvidia-smi was not found on PATH")
        self.binary = binary
        initial = self._query_gpus()
        self._inventory = [
            {
                "physical_index": gpu["physical_index"],
                "uuid": gpu["uuid"],
                "name": gpu["name"],
                "pci_bus_id": gpu["pci_bus_id"],
                "memory_total_mib": gpu["memory_total_mib"],
            }
            for gpu in initial
        ]

    def _query(self, fields: Sequence[str], query_kind: str) -> list[list[str]]:
        command = [
            self.binary,
            f"--query-{query_kind}={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(detail or f"nvidia-smi exited {completed.returncode}")
        if not completed.stdout.strip():
            return []
        return [
            [column.strip() for column in row]
            for row in csv.reader(io.StringIO(completed.stdout))
            if row
        ]

    def _query_gpus(self) -> list[dict[str, Any]]:
        gpus: list[dict[str, Any]] = []
        for row in self._query(self.GPU_FIELDS, "gpu"):
            if len(row) != len(self.GPU_FIELDS):
                continue
            values = dict(zip(self.GPU_FIELDS, row))
            gpus.append(
                {
                    "physical_index": _number(values["index"], int),
                    "uuid": values["uuid"],
                    "name": values["name"],
                    "pci_bus_id": values["pci.bus_id"],
                    "utilization_gpu_percent": _number(values["utilization.gpu"], float),
                    "utilization_memory_percent": _number(
                        values["utilization.memory"], float
                    ),
                    "memory_total_mib": _number(values["memory.total"], float),
                    "memory_used_mib": _number(values["memory.used"], float),
                    "memory_free_mib": _number(values["memory.free"], float),
                    "power_w": _number(values["power.draw"], float),
                    "temperature_c": _number(values["temperature.gpu"], float),
                    "performance_state": values["pstate"],
                    "compute_mode": values["compute_mode"],
                    "compute_processes": [],
                    "error": None,
                }
            )
        return gpus

    def _query_processes(self) -> list[dict[str, Any]]:
        processes: list[dict[str, Any]] = []
        for row in self._query(self.PROCESS_FIELDS, "compute-apps"):
            if len(row) != len(self.PROCESS_FIELDS):
                continue
            values = dict(zip(self.PROCESS_FIELDS, row))
            processes.append(
                {
                    "gpu_uuid": values["gpu_uuid"],
                    "pid": _number(values["pid"], int),
                    "process_name": values["process_name"],
                    "used_memory_mib": _number(values["used_gpu_memory"], float),
                }
            )
        return processes

    def inventory(self) -> list[dict[str, Any]]:
        return [dict(device) for device in self._inventory]

    def sample(self) -> list[dict[str, Any]]:
        gpus = self._query_gpus()
        process_error = None
        try:
            processes = self._query_processes()
        except Exception as exc:
            processes = []
            process_error = str(exc)
        by_uuid: dict[str, list[dict[str, Any]]] = {}
        for process in processes:
            by_uuid.setdefault(str(process.pop("gpu_uuid")), []).append(process)
        for gpu in gpus:
            gpu["compute_processes"] = by_uuid.get(str(gpu["uuid"]), [])
            if process_error:
                gpu["compute_processes_error"] = process_error
        return gpus


def _make_gpu_backend(mode: str) -> tuple[GpuBackend, list[str]]:
    attempts: list[str] = []
    if mode == "none":
        return GpuBackend(), attempts
    if mode in {"auto", "nvml"}:
        try:
            return NvmlGpuBackend(), attempts
        except Exception as exc:
            attempts.append(f"pynvml: {exc}")
            if mode == "nvml":
                return GpuBackend(), attempts
    if mode in {"auto", "nvidia-smi"}:
        try:
            return NvidiaSmiGpuBackend(), attempts
        except Exception as exc:
            attempts.append(f"nvidia-smi: {exc}")
    return GpuBackend(), attempts


def _logical_gpu_mapping(
    inventory: Sequence[dict[str, Any]], cuda_visible_devices: str | None
) -> list[dict[str, Any]]:
    by_index = {str(device.get("physical_index")): device for device in inventory}
    devices_by_uuid = [device for device in inventory if device.get("uuid")]

    if cuda_visible_devices is None:
        selectors = [str(device.get("physical_index")) for device in inventory]
        source = "inferred_all_physical_devices"
    else:
        visible = cuda_visible_devices.strip()
        selectors = [] if visible in {"", "-1"} else [part.strip() for part in visible.split(",")]
        source = "CUDA_VISIBLE_DEVICES"

    mappings: list[dict[str, Any]] = []
    for logical_index, selector in enumerate(selectors):
        device = by_index.get(selector)
        confidence = "index_assumption" if device else "unresolved"
        if device is None:
            matching = [
                candidate
                for candidate in devices_by_uuid
                if str(candidate["uuid"]).startswith(selector)
                or selector.startswith(str(candidate["uuid"]))
            ]
            if len(matching) == 1:
                device = matching[0]
                confidence = "uuid_match"
        mappings.append(
            {
                "logical_index": logical_index,
                "selector": selector,
                "physical_index": device.get("physical_index") if device else None,
                "uuid": device.get("uuid") if device else None,
                "name": device.get("name") if device else None,
                "source": source,
                "confidence": confidence,
            }
        )
    return mappings


class HostSampler:
    def __init__(self) -> None:
        assert psutil is not None
        psutil.cpu_percent(interval=None, percpu=True)

    def sample(self) -> dict[str, Any]:
        assert psutil is not None
        memory = psutil.virtual_memory()
        logical_cpu_percent = psutil.cpu_percent(interval=None, percpu=True)
        try:
            load_1m, load_5m, load_15m = os.getloadavg()
        except (AttributeError, OSError):
            load_1m = load_5m = load_15m = None
        return {
            "cpu_percent": _safe_mean(logical_cpu_percent),
            "logical_cpu_percent": logical_cpu_percent,
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "load_1m": load_1m,
            "load_5m": load_5m,
            "load_15m": load_15m,
            "memory_total_bytes": memory.total,
            "memory_available_bytes": memory.available,
            "memory_used_bytes": memory.used,
            "memory_percent": memory.percent,
        }


class ProcessTreeSampler:
    def __init__(self, root_pid: int | None) -> None:
        assert psutil is not None
        self.root_pid = root_pid
        self.root_create_time: float | None = None
        self.previous_cpu: dict[tuple[int, float], float] = {}
        self.previous_monotonic = time.monotonic()
        self.previous_wall_time = time.time()
        if root_pid is not None:
            initial = self._collect()
            self.previous_cpu = {
                (item["pid"], item["create_time"]): item["cpu_time_s"]
                for item in initial["processes"]
            }

    def _collect(self) -> dict[str, Any]:
        assert psutil is not None
        if self.root_pid is None:
            return {"exists": False, "processes": [], "error": None}
        try:
            root = psutil.Process(self.root_pid)
            root_create_time = root.create_time()
            if self.root_create_time is None:
                self.root_create_time = root_create_time
            elif root_create_time != self.root_create_time:
                return {
                    "exists": False,
                    "processes": [],
                    "error": "root PID was reused by a different process",
                }
            processes = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return {"exists": False, "processes": [], "error": "root process exited"}
        except psutil.AccessDenied as exc:
            return {"exists": False, "processes": [], "error": str(exc)}

        details: list[dict[str, Any]] = []
        seen: set[int] = set()
        access_errors = 0
        for process in processes:
            if process.pid in seen:
                continue
            seen.add(process.pid)
            try:
                with process.oneshot():
                    cpu_times = process.cpu_times()
                    details.append(
                        {
                            "pid": process.pid,
                            "ppid": process.ppid(),
                            "name": process.name(),
                            "status": process.status(),
                            "create_time": process.create_time(),
                            "user_cpu_s": cpu_times.user,
                            "system_cpu_s": cpu_times.system,
                            "cpu_time_s": cpu_times.user + cpu_times.system,
                            "rss_bytes": process.memory_info().rss,
                            "thread_count": process.num_threads(),
                        }
                    )
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
            except psutil.AccessDenied:
                access_errors += 1
        error = f"access denied for {access_errors} process(es)" if access_errors else None
        return {"exists": True, "processes": details, "error": error}

    def sample(self, now_monotonic: float, now_wall_time: float) -> dict[str, Any] | None:
        if self.root_pid is None:
            return None
        collected = self._collect()
        processes = collected["processes"]
        elapsed = max(now_monotonic - self.previous_monotonic, 1e-9)
        delta_cpu = 0.0
        current_cpu: dict[tuple[int, float], float] = {}
        for process in processes:
            identity = (process["pid"], process["create_time"])
            current = process["cpu_time_s"]
            current_cpu[identity] = current
            previous = self.previous_cpu.get(identity)
            if previous is not None:
                delta_cpu += max(0.0, current - previous)
            elif process["create_time"] >= self.previous_wall_time - 0.01:
                delta_cpu += max(0.0, current)

        logical_cpus = psutil.cpu_count(logical=True) if psutil is not None else None
        cpu_percent = 100.0 * delta_cpu / elapsed
        result = {
            "root_pid": self.root_pid,
            "exists": collected["exists"],
            "process_count": len(processes),
            "cpu_percent": cpu_percent,
            "cpu_percent_of_machine": (
                cpu_percent / logical_cpus if logical_cpus else None
            ),
            "user_cpu_s": sum(item["user_cpu_s"] for item in processes),
            "system_cpu_s": sum(item["system_cpu_s"] for item in processes),
            "rss_bytes": sum(item["rss_bytes"] for item in processes),
            "thread_count": sum(item["thread_count"] for item in processes),
            "processes": processes,
            "error": collected["error"],
        }
        self.previous_cpu = current_cpu
        self.previous_monotonic = now_monotonic
        self.previous_wall_time = now_wall_time
        return result


class SampleWriter:
    def __init__(self, output_dir: Path, prefix: str, metadata: dict[str, Any]) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = output_dir / f"{prefix}.jsonl"
        self.csv_path = output_dir / f"{prefix}.csv"
        self.metadata_path = output_dir / f"{prefix}.metadata.json"
        self.jsonl_file = self.jsonl_path.open("x", encoding="utf-8", buffering=1)
        try:
            self.csv_file = self.csv_path.open(
                "x", encoding="utf-8", newline="", buffering=1
            )
        except Exception:
            self.jsonl_file.close()
            raise
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=CSV_FIELDS)
        self.csv_writer.writeheader()
        with self.metadata_path.open("x", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
            metadata_file.write("\n")
        self._write_jsonl(metadata)

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        self.jsonl_file.write(_json_text(record) + "\n")
        self.jsonl_file.flush()

    def write_sample(
        self,
        sample: dict[str, Any],
        cuda_visible_devices: str | None,
        logical_gpu_map: Sequence[dict[str, Any]],
    ) -> None:
        self._write_jsonl(sample)
        host = sample["host"]
        process_tree = sample.get("process_tree") or {}
        gpus = sample.get("gpus") or []
        row = {
            "schema_version": SCHEMA_VERSION,
            "sequence": sample["sequence"],
            "timestamp_utc": sample["timestamp_utc"],
            "elapsed_s": sample["elapsed_s"],
            "host_cpu_percent": host["cpu_percent"],
            "logical_cpu_percent_json": _json_text(
                host.get("logical_cpu_percent") or []
            ),
            "host_cpu_count_logical": host["cpu_count_logical"],
            "host_cpu_count_physical": host["cpu_count_physical"],
            "host_load_1m": host["load_1m"],
            "host_load_5m": host["load_5m"],
            "host_load_15m": host["load_15m"],
            "host_memory_total_bytes": host["memory_total_bytes"],
            "host_memory_available_bytes": host["memory_available_bytes"],
            "host_memory_used_bytes": host["memory_used_bytes"],
            "host_memory_percent": host["memory_percent"],
            "root_pid": process_tree.get("root_pid"),
            "process_tree_exists": process_tree.get("exists"),
            "process_count": process_tree.get("process_count"),
            "process_tree_cpu_percent": process_tree.get("cpu_percent"),
            "process_tree_cpu_percent_of_machine": process_tree.get(
                "cpu_percent_of_machine"
            ),
            "process_tree_user_cpu_s": process_tree.get("user_cpu_s"),
            "process_tree_system_cpu_s": process_tree.get("system_cpu_s"),
            "process_tree_rss_bytes": process_tree.get("rss_bytes"),
            "process_tree_thread_count": process_tree.get("thread_count"),
            "process_tree_error": process_tree.get("error"),
            "gpu_backend": sample["gpu_backend"],
            "gpu_count": len(gpus),
            "gpu_utilization_mean_percent": _safe_mean(
                gpu.get("utilization_gpu_percent") for gpu in gpus
            ),
            "gpu_memory_used_total_mib": sum(
                float(gpu.get("memory_used_mib") or 0) for gpu in gpus
            ),
            "gpu_compute_process_count": sum(
                len(gpu.get("compute_processes") or []) for gpu in gpus
            ),
            "gpu_error": sample.get("gpu_error"),
            "cuda_visible_devices": cuda_visible_devices,
            "logical_gpu_map_json": _json_text(logical_gpu_map),
            "processes_json": _json_text(process_tree.get("processes") or []),
            "gpus_json": _json_text(gpus),
        }
        self.csv_writer.writerow(row)
        self.csv_file.flush()

    def write_summary(self, summary: dict[str, Any]) -> None:
        self._write_jsonl(summary)

    def close(self) -> None:
        self.jsonl_file.close()
        self.csv_file.close()


class StopController:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.reason = "completed"

    def handle_signal(self, signum: int, _frame: Any) -> None:
        if not self.event.is_set():
            try:
                self.reason = signal.Signals(signum).name
            except ValueError:
                self.reason = f"signal_{signum}"
            self.event.set()


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _file_prefix(value: str) -> str:
    if not value or Path(value).name != value or value in {".", ".."}:
        raise argparse.ArgumentTypeError("must be a non-empty filename prefix")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample host, process-tree, and NVIDIA GPU resources to JSONL and CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Example:
  python scripts/monitor_benchmark_resources.py \\
    --output-dir results/my-run/resources \\
    --root-pid 12345 --stop-when-root-exits --interval 1

When CUDA_VISIBLE_DEVICES=1,2 is set, logical cuda:0 and cuda:1 are recorded
as mappings to physical GPU 1 and 2 in the metadata sidecar.
""",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for <prefix>.jsonl, <prefix>.csv, and metadata JSON.",
    )
    parser.add_argument(
        "--prefix",
        type=_file_prefix,
        default="resources",
        help="Output filename prefix (default: resources). Existing files are not overwritten.",
    )
    parser.add_argument(
        "--interval",
        type=_positive_float,
        default=1.0,
        help="Sampling interval in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--root-pid",
        type=_positive_int,
        help="Optional benchmark root PID; its recursive process tree is aggregated.",
    )
    parser.add_argument(
        "--stop-when-root-exits",
        action="store_true",
        help="Stop after observing that --root-pid exited or was reused.",
    )
    parser.add_argument(
        "--duration",
        type=_positive_float,
        help="Optional maximum monitoring duration in seconds.",
    )
    parser.add_argument(
        "--gpu-backend",
        choices=("auto", "nvml", "nvidia-smi", "none"),
        default="auto",
        help="GPU sampling backend; auto prefers pynvml then nvidia-smi (default: auto).",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        help="Override CUDA_VISIBLE_DEVICES for mapping metadata only; does not change visibility.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    if psutil is None:
        print(
            "ERROR: psutil is required; install the YiGraph requirements first.",
            file=sys.stderr,
        )
        return 2
    if args.stop_when_root_exits and args.root_pid is None:
        print("ERROR: --stop-when-root-exits requires --root-pid.", file=sys.stderr)
        return 2

    cuda_visible_devices = (
        args.cuda_visible_devices
        if args.cuda_visible_devices is not None
        else os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    gpu_backend, backend_errors = _make_gpu_backend(args.gpu_backend)
    inventory = gpu_backend.inventory()
    logical_gpu_map = _logical_gpu_mapping(inventory, cuda_visible_devices)
    started_at = _utc_now()
    metadata = {
        "record_type": "metadata",
        "schema_version": SCHEMA_VERSION,
        "started_at_utc": started_at,
        "hostname": socket.gethostname(),
        "monitor_pid": os.getpid(),
        "root_pid": args.root_pid,
        "interval_s": args.interval,
        "duration_s": args.duration,
        "gpu_backend_requested": args.gpu_backend,
        "gpu_backend_selected": gpu_backend.name,
        "gpu_backend_initialization_errors": backend_errors,
        "physical_gpus": inventory,
        "cuda_visible_devices": cuda_visible_devices,
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "logical_gpu_map": logical_gpu_map,
        "units": {
            "cpu": "percent; process-tree 100% equals one logical CPU",
            "memory": "bytes for host/processes; MiB for GPUs",
            "power": "watts",
            "temperature": "degrees Celsius",
        },
    }

    writer: SampleWriter | None = None
    controller = StopController()
    previous_sigint = signal.signal(signal.SIGINT, controller.handle_signal)
    previous_sigterm = signal.signal(signal.SIGTERM, controller.handle_signal)
    sample_count = 0
    start_monotonic = time.monotonic()
    end_reason = "completed"
    try:
        writer = SampleWriter(args.output_dir, args.prefix, metadata)
        print(f"RESOURCE_JSONL={writer.jsonl_path}", flush=True)
        print(f"RESOURCE_CSV={writer.csv_path}", flush=True)
        print(f"RESOURCE_METADATA={writer.metadata_path}", flush=True)
        if backend_errors:
            print(
                "GPU_BACKEND_WARNINGS=" + " | ".join(backend_errors),
                file=sys.stderr,
                flush=True,
            )

        host_sampler = HostSampler()
        process_sampler = ProcessTreeSampler(args.root_pid)
        next_sample = start_monotonic
        duration_deadline = (
            start_monotonic + args.duration if args.duration is not None else None
        )

        while not controller.event.is_set():
            now = time.monotonic()
            if duration_deadline is not None and now >= duration_deadline:
                end_reason = "duration"
                break
            wait_s = max(0.0, next_sample - now)
            if duration_deadline is not None:
                wait_s = min(wait_s, max(0.0, duration_deadline - now))
            if controller.event.wait(wait_s):
                end_reason = controller.reason
                break
            now = time.monotonic()
            if duration_deadline is not None and now >= duration_deadline:
                end_reason = "duration"
                break
            if now + 1e-9 < next_sample:
                continue

            wall_time = time.time()
            gpu_error = None
            try:
                gpus = gpu_backend.sample()
            except Exception as exc:
                gpus = []
                gpu_error = str(exc)
            process_tree = process_sampler.sample(now, wall_time)
            sample = {
                "record_type": "sample",
                "schema_version": SCHEMA_VERSION,
                "sequence": sample_count,
                "timestamp_utc": _utc_now(),
                "elapsed_s": now - start_monotonic,
                "host": host_sampler.sample(),
                "process_tree": process_tree,
                "gpu_backend": gpu_backend.name,
                "gpus": gpus,
                "gpu_error": gpu_error,
            }
            writer.write_sample(sample, cuda_visible_devices, logical_gpu_map)
            sample_count += 1

            if (
                args.stop_when_root_exits
                and process_tree is not None
                and not process_tree["exists"]
            ):
                end_reason = "root_process_exited"
                break

            next_sample += args.interval
            if next_sample <= now:
                missed = int((now - next_sample) // args.interval) + 1
                next_sample += missed * args.interval
    except KeyboardInterrupt:
        end_reason = "SIGINT"
    except FileExistsError as exc:
        print(f"ERROR: output file already exists: {exc.filename}", file=sys.stderr)
        return 2
    finally:
        elapsed = time.monotonic() - start_monotonic
        if controller.event.is_set():
            end_reason = controller.reason
        if writer is not None:
            try:
                writer.write_summary(
                    {
                        "record_type": "summary",
                        "schema_version": SCHEMA_VERSION,
                        "ended_at_utc": _utc_now(),
                        "elapsed_s": elapsed,
                        "sample_count": sample_count,
                        "stop_reason": end_reason,
                    }
                )
            finally:
                writer.close()
        gpu_backend.close()
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
