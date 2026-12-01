"""Online CPU/GPU placement and GPU-sharing coordination.

This module deliberately keeps policy above the native kernels.  The device
policy is inspired by the runtime-monitor loop in *Agentic CPU-GPU
Scheduling*: it maintains bounded running averages, performs symmetric
measurements on both devices, periodically reprobes the alternative, emits a
swap probe when the VRAM budget would be exceeded, and asks the configured
YiGraph LLM for a mapping when comparable online evidence exists.

``GpuSharingCoordinator`` is an operator/request-level approximation of GUST.
It uses measured interconnect intensity (transfer time / kernel time) and
records whether a transfer-intensive graph call overlaps a device-intensive
LLM call.  It does not claim CUDA-call interception, stream reprioritization,
MPS context accounting, or kernel-level preemption; those controls are not
exposed by Ollama's HTTP interface.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Deque, Dict, Mapping, Optional

from aag.reasoner.async_call import call_reasoner_async
from aag.utils.stage_tracing import get_trace_context, log_stage_event, stage_timer


logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _device_name(value: Any) -> str:
    normalized = str(value or "auto").strip().lower()
    if normalized == "gpu":
        normalized = "cuda"
    if normalized.startswith("cuda:"):
        normalized = "cuda"
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    return normalized


@dataclass(frozen=True)
class ScheduleDecision:
    algorithm: str
    device: str
    source: str
    reason: str
    round_index: int
    monitor_snapshot: Dict[str, Any]
    scheduler_llm_wall_s: float = 0.0
    probe_kind: Optional[str] = None
    exploration_hint: Optional[str] = None
    mapping_changed: bool = False


class _Window:
    def __init__(self, capacity: int):
        self.values: Deque[float] = deque(maxlen=capacity)

    def add(self, value: float) -> None:
        if value >= 0.0:
            self.values.append(float(value))

    def snapshot(self) -> Dict[str, Any]:
        if not self.values:
            return {"count": 0, "mean_s": None, "min_s": None, "max_s": None}
        return {
            "count": len(self.values),
            "mean_s": sum(self.values) / len(self.values),
            "min_s": min(self.values),
            "max_s": max(self.values),
        }


class AgenticDeviceScheduler:
    """Choose CPU or CUDA using only online measurements and capabilities."""

    SUPPORTED: Mapping[str, tuple[str, ...]] = {
        "pagerank": ("cpu", "cuda"),
        "betweenness_centrality": ("cpu", "cuda"),
    }

    def __init__(self) -> None:
        self.enabled = os.getenv("YIGRAPH_HETERO_SCHEDULER", "off").strip().lower() in {
            "agentic", "on", "true", "1"
        }
        self.window_size = _positive_int("YIGRAPH_SCHEDULER_WINDOW", 8)
        self.mapping_ttl = _positive_int("YIGRAPH_SCHEDULER_MAPPING_TTL", 8)
        self.reprobe_interval = _positive_int("YIGRAPH_SCHEDULER_REPROBE_INTERVAL", 16)
        self.stagnation_rounds = _positive_int("YIGRAPH_SCHEDULER_STAGNATION_ROUNDS", 3)
        self.vram_budget_bytes = int(
            float(os.getenv("YIGRAPH_GRAPH_VRAM_BUDGET_GB", "20")) * (1024**3)
        )
        self._windows: Dict[tuple[str, str, str], _Window] = defaultdict(
            lambda: _Window(self.window_size)
        )
        self._rounds: Dict[str, int] = defaultdict(int)
        self._mappings: Dict[str, str] = {}
        self._mapping_age: Dict[str, int] = defaultdict(int)
        self._mapping_repeats: Dict[str, int] = defaultdict(int)
        self._gpu_bytes: Dict[str, int] = defaultdict(int)
        # A completed-observation count alone is insufficient under concurrent
        # arrivals: a second caller can make its decision while the first probe
        # is still executing.  Track probe assignments until they are observed
        # (or abandoned) so initial probes are distributed symmetrically rather
        # than all being sent to the first device in ``SUPPORTED``.
        self._inflight_probes: Dict[tuple[str, str], int] = defaultdict(int)
        self._decision_locks: Dict[str, asyncio.Lock] = {}
        self._decision_loop: Optional[asyncio.AbstractEventLoop] = None
        self._state_lock = threading.RLock()
        self._log_lock = threading.Lock()

    def _lock_for_loop(self, algorithm: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._decision_loop is not loop:
            self._decision_locks = {}
            self._decision_loop = loop
        lock = self._decision_locks.get(algorithm)
        if lock is None:
            lock = asyncio.Lock()
            self._decision_locks[algorithm] = lock
        return lock

    def _snapshot(self, algorithm: str) -> Dict[str, Any]:
        with self._state_lock:
            devices: Dict[str, Any] = {}
            for device in self.SUPPORTED.get(algorithm, ("cpu",)):
                devices[device] = {
                    "service": self._windows[(algorithm, device, "service")].snapshot(),
                    "queue": self._windows[(algorithm, device, "queue")].snapshot(),
                    "transfer": self._windows[(algorithm, device, "transfer")].snapshot(),
                    "kernel": self._windows[(algorithm, device, "kernel")].snapshot(),
                    "observed_vram_bytes": self._gpu_bytes.get(algorithm, 0),
                    "inflight_probe_count": self._inflight_probes[
                        (algorithm, device)
                    ],
                }
            return {
                "algorithm": algorithm,
                "devices": devices,
                "current_mapping": self._mappings.get(algorithm),
                "vram_budget_bytes": self.vram_budget_bytes,
            }

    def _write(self, event: Mapping[str, Any]) -> None:
        destination = os.getenv("YIGRAPH_SCHEDULER_DECISION_LOG", "").strip()
        if not destination:
            return
        payload = {**get_trace_context(), **event, "timestamp_ns": time.time_ns()}
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_lock, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str))
            handle.write("\n")

    @staticmethod
    def _mean(snapshot: Mapping[str, Any], device: str, metric: str) -> Optional[float]:
        value = snapshot["devices"][device][metric].get("mean_s")
        return None if value is None else float(value)

    def _probe_choice(self, algorithm: str, snapshot: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
        devices = self.SUPPORTED[algorithm]
        observed_counts = {
            device: snapshot["devices"][device]["service"]["count"] for device in devices
        }
        effective_counts = {
            device: observed_counts[device]
            + int(snapshot["devices"][device].get("inflight_probe_count", 0))
            for device in devices
        }
        if any(observed_counts[device] == 0 for device in devices):
            # Symmetric initial probes: neither device is declared preferred
            # until a real call has been observed on both sides.  In-flight
            # assignments participate in balancing, preventing concurrent
            # callers from all selecting CPU before the first observation.
            probe_kind = (
                "symmetric_probe"
                if any(effective_counts[device] == 0 for device in devices)
                else "concurrent_symmetric_probe"
            )
            return (
                min(
                    devices,
                    key=lambda item: (effective_counts[item], devices.index(item)),
                ),
                probe_kind,
            )
        round_index = self._rounds[algorithm]
        current = self._mappings.get(algorithm)
        if current and round_index % self.reprobe_interval == 0:
            alternative = next(device for device in devices if device != current)
            return alternative, "periodic_symmetric_reprobe"

        predicted = self._gpu_bytes.get(algorithm, 0)
        if current == "cuda" and predicted > self.vram_budget_bytes:
            return "cpu", "swap_reprobe_vram"
        return None, None

    def _prompt(
        self,
        algorithm: str,
        snapshot: Mapping[str, Any],
        exploration_hint: Optional[str],
    ) -> str:
        return (
            "You are the online device scheduler for one ready YiGraph graph operator. "
            "Choose exactly one supported device using only the runtime evidence below. "
            "Minimize observed service plus queue time while respecting the VRAM budget. "
            "Do not assume offline benchmark results. Return one JSON object with keys "
            "device ('cpu' or 'cuda') and reason (short string).\n"
            f"Algorithm: {algorithm}\n"
            f"Supported devices: {list(self.SUPPORTED[algorithm])}\n"
            f"Runtime monitor: {json.dumps(snapshot, sort_keys=True)}\n"
            f"Exploration hint: {exploration_hint or 'none'}"
        )

    async def choose(
        self,
        algorithm: str,
        requested_device: Any,
        *,
        reasoner: Any = None,
    ) -> ScheduleDecision:
        requested = _device_name(requested_device)
        supported = self.SUPPORTED.get(algorithm)
        if supported is None:
            device = "cpu" if requested == "auto" else requested
            return ScheduleDecision(
                algorithm, device, "capability_default", "operator is not dual-ended",
                0, {},
            )
        if requested != "auto":
            if requested not in supported:
                raise RuntimeError(
                    f"{algorithm} has no implementation for explicit device {requested}"
                )
            decision = ScheduleDecision(
                algorithm, requested, "explicit", "caller explicitly selected device",
                self._rounds[algorithm], self._snapshot(algorithm),
            )
            self._write({"event": "decision", **asdict(decision)})
            log_stage_event(
                logger, "decision", "scheduler.device", **asdict(decision)
            )
            return decision
        if not self.enabled:
            mode = os.getenv("YIGRAPH_NATIVE_EXECUTION", "auto").strip().lower()
            device = "cuda" if mode == "cuda" else "cpu"
            decision = ScheduleDecision(
                algorithm, device, "environment_default",
                f"heterogeneous scheduler disabled; native mode is {mode}",
                self._rounds[algorithm], self._snapshot(algorithm),
            )
            self._write({"event": "decision", **asdict(decision)})
            log_stage_event(
                logger, "decision", "scheduler.device", **asdict(decision)
            )
            return decision

        # Serialize mapping state for one algorithm, but never hold a global
        # scheduler lock across an LLM call: independent PageRank and BC
        # decisions may use the configured LLM concurrency in parallel.
        async with self._lock_for_loop(algorithm):
            with self._state_lock:
                self._rounds[algorithm] += 1
                round_index = self._rounds[algorithm]
                self._mapping_age[algorithm] += 1
            snapshot = self._snapshot(algorithm)
            probe_device, probe_kind = self._probe_choice(algorithm, snapshot)
            if probe_device:
                with self._state_lock:
                    self._inflight_probes[(algorithm, probe_device)] += 1
                decision = ScheduleDecision(
                    algorithm, probe_device, "online_probe", probe_kind or "probe",
                    round_index, snapshot, probe_kind=probe_kind,
                )
                self._write({"event": "decision", **asdict(decision)})
                log_stage_event(
                    logger, "decision", "scheduler.device", **asdict(decision)
                )
                return decision

            with self._state_lock:
                current = self._mappings.get(algorithm)
                age = self._mapping_age[algorithm]
                repeats = self._mapping_repeats[algorithm]
            if current and age < self.mapping_ttl:
                decision = ScheduleDecision(
                    algorithm, current, "cached_mapping", "reuse mapping within round TTL",
                    round_index, snapshot,
                )
                self._write({"event": "decision", **asdict(decision)})
                log_stage_event(
                    logger, "decision", "scheduler.device", **asdict(decision)
                )
                return decision

            exploration_hint = None
            if repeats >= self.stagnation_rounds:
                exploration_hint = (
                    "The mapping has repeated; reconsider the alternative if its online "
                    "queue-plus-service evidence is competitive."
                )

            llm_started = time.perf_counter()
            parsed: Any = None
            if reasoner is not None:
                # YiGraph passes the public Reasoner facade here.  Provider-level
                # free-form prompting lives on ``Reasoner.env``; unit-test and
                # alternate providers may expose it directly.  Keep admission
                # keyed by the shared facade so scheduler calls participate in
                # the same per-Reasoner concurrency budget as workflow planning.
                prompt_target = getattr(reasoner, "env", reasoner)
                execute_prompt = getattr(prompt_target, "execute_prompt", None)
                if not callable(execute_prompt):
                    raise TypeError(
                        "agentic scheduler requires a Reasoner or provider with "
                        "an execute_prompt method"
                    )
                with stage_timer(logger, "scheduler.llm", algorithm=algorithm):
                    parsed = await call_reasoner_async(
                        reasoner,
                        execute_prompt,
                        self._prompt(algorithm, snapshot, exploration_hint),
                        parse_json=True,
                        operation_name="agentic_device_scheduler",
                    )
            llm_wall_s = time.perf_counter() - llm_started
            try:
                chosen = _device_name(parsed.get("device")) if isinstance(parsed, dict) else "auto"
            except (ValueError, AttributeError):
                chosen = "auto"
            if chosen not in supported:
                # This is an online-evidence fallback, not an offline oracle.
                chosen = min(
                    supported,
                    key=lambda device: (
                        (self._mean(snapshot, device, "service") or float("inf"))
                        + (self._mean(snapshot, device, "queue") or 0.0)
                    ),
                )
                source = "online_monitor_fallback"
                reason = "scheduler LLM returned no valid supported device"
            else:
                source = "scheduler_llm"
                reason = str(parsed.get("reason", "runtime evidence"))

            with self._state_lock:
                previous = self._mappings.get(algorithm)
                changed = previous is not None and previous != chosen
                self._mappings[algorithm] = chosen
                self._mapping_age[algorithm] = 0
                self._mapping_repeats[algorithm] = (
                    self._mapping_repeats[algorithm] + 1 if previous == chosen else 0
                )
            decision = ScheduleDecision(
                algorithm, chosen, source, reason, round_index, snapshot,
                scheduler_llm_wall_s=llm_wall_s,
                exploration_hint=exploration_hint,
                mapping_changed=changed,
            )
            self._write({"event": "decision", "llm_response": parsed, **asdict(decision)})
            log_stage_event(logger, "decision", "scheduler.device", **asdict(decision))
            return decision

    def observe(
        self,
        algorithm: str,
        decision: ScheduleDecision,
        response: Mapping[str, Any],
        *,
        call_wall_s: float,
    ) -> None:
        actual = _device_name(response.get("device", decision.device))
        service = float(response.get("native_service_wall_s") or call_wall_s)
        queue = float(response.get("native_admission_wait_s") or 0.0) + float(
            response.get("mcp_executor_queue_wait_s") or 0.0
        )
        transfer = (
            float(response.get("gpu_graph_h2d_ms") or 0.0)
            + float(response.get("gpu_result_d2h_ms") or 0.0)
        ) / 1000.0
        kernel = float(response.get("gpu_kernel_ms") or 0.0) / 1000.0
        with self._state_lock:
            if decision.source == "online_probe":
                probe_key = (algorithm, decision.device)
                self._inflight_probes[probe_key] = max(
                    0, self._inflight_probes[probe_key] - 1
                )
            self._windows[(algorithm, actual, "service")].add(service)
            self._windows[(algorithm, actual, "queue")].add(queue)
            self._windows[(algorithm, actual, "transfer")].add(transfer)
            self._windows[(algorithm, actual, "kernel")].add(kernel)
            self._gpu_bytes[algorithm] = max(
                self._gpu_bytes[algorithm],
                int(response.get("gpu_graph_h2d_bytes") or 0)
                + int(response.get("gpu_result_d2h_bytes") or 0),
            )
        event = {
            "event": "observation",
            "algorithm": algorithm,
            "requested_device": decision.device,
            "actual_device": actual,
            "service_s": service,
            "queue_s": queue,
            "transfer_s": transfer,
            "kernel_s": kernel,
            "call_wall_s": call_wall_s,
            "backend": response.get("execution_backend"),
        }
        self._write(event)
        log_stage_event(
            logger,
            "observation",
            "scheduler.monitor",
            **{key: value for key, value in event.items() if key != "event"},
        )

    def abandon(
        self,
        algorithm: str,
        decision: ScheduleDecision,
        *,
        reason: str,
    ) -> None:
        """Release an in-flight probe reservation after a failed tool call."""
        released = False
        if decision.source == "online_probe":
            with self._state_lock:
                probe_key = (algorithm, decision.device)
                if self._inflight_probes[probe_key] > 0:
                    self._inflight_probes[probe_key] -= 1
                    released = True
        event = {
            "event": "probe_abandoned",
            "algorithm": algorithm,
            "device": decision.device,
            "decision_source": decision.source,
            "reservation_released": released,
            "reason": reason,
        }
        self._write(event)
        log_stage_event(
            logger,
            "probe_abandoned",
            "scheduler.monitor",
            **{key: value for key, value in event.items() if key != "event"},
        )

    def gpu_intensity(self, algorithm: str) -> Optional[float]:
        snapshot = self._snapshot(algorithm)
        transfer = self._mean(snapshot, "cuda", "transfer")
        kernel = self._mean(snapshot, "cuda", "kernel")
        if transfer is None or kernel is None or kernel <= 0.0:
            return None
        return transfer / kernel


class GpuSharingCoordinator:
    """Record and encourage request-level transfer/device overlap on one GPU."""

    def __init__(self) -> None:
        self.enabled = _env_bool("YIGRAPH_GUST_ENABLED", False)
        self.graph_gpu = os.getenv("YIGRAPH_GRAPH_PHYSICAL_GPU", "").strip()
        self.llm_gpu = os.getenv("YIGRAPH_LLM_PHYSICAL_GPU", "").strip()
        self.same_physical_gpu = bool(
            self.graph_gpu and self.llm_gpu and self.graph_gpu == self.llm_gpu
        )
        self.pair_wait_s = max(
            0.0, float(os.getenv("YIGRAPH_GUST_PAIR_WAIT_MS", "2")) / 1000.0
        )
        self._active: Dict[str, int] = defaultdict(int)
        self._condition: Optional[asyncio.Condition] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _condition_for_loop(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._condition is None or self._loop is not loop:
            self._condition = asyncio.Condition()
            self._loop = loop
        return self._condition

    @contextlib.asynccontextmanager
    async def admit(
        self,
        *,
        owner: str,
        activity_class: str,
        algorithm: Optional[str] = None,
        intensity: Optional[float] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        active_policy = self.enabled and self.same_physical_gpu
        condition = self._condition_for_loop()
        queued_ns = time.time_ns()
        waited_s = 0.0
        overlap_at_start = False
        pair_wait_attempted = False
        pair_wait_satisfied = False
        if active_policy and activity_class == "transfer_intensive" and self.pair_wait_s:
            wait_started = time.perf_counter()
            async with condition:
                if self._active["device_intensive"] == 0:
                    pair_wait_attempted = True
                    try:
                        await asyncio.wait_for(
                            condition.wait_for(
                                lambda: self._active["device_intensive"] > 0
                            ),
                            timeout=self.pair_wait_s,
                        )
                        pair_wait_satisfied = True
                    except asyncio.TimeoutError:
                        pass
            waited_s = time.perf_counter() - wait_started

        async with condition:
            opposite = (
                "device_intensive"
                if activity_class == "transfer_intensive"
                else "transfer_intensive"
            )
            overlap_at_start = self._active[opposite] > 0
            self._active[activity_class] += 1
            condition.notify_all()
            snapshot = dict(self._active)
        if not active_policy:
            policy_action = "observe_only"
        elif activity_class != "transfer_intensive":
            policy_action = "register_device_activity"
        elif pair_wait_attempted and pair_wait_satisfied:
            policy_action = "pair_wait_matched"
        elif pair_wait_attempted:
            policy_action = "pair_wait_timeout"
        else:
            policy_action = "admit_with_existing_device_activity"
        metadata = {
            "owner": owner,
            "algorithm": algorithm,
            "activity_class": activity_class,
            "interconnect_intensity": intensity,
            "policy_active": active_policy,
            "same_physical_gpu": self.same_physical_gpu,
            "queued_ns": queued_ns,
            "admitted_ns": time.time_ns(),
            "admission_wait_s": waited_s,
            "policy_action": policy_action,
            "pair_wait_budget_s": self.pair_wait_s,
            "pair_wait_attempted": pair_wait_attempted,
            "pair_wait_satisfied": pair_wait_satisfied,
            "opposite_active_at_start": overlap_at_start,
            "active_snapshot": snapshot,
            "control_granularity": "request_or_operator",
        }
        log_stage_event(logger, "admit", "gpu_sharing.admission", **metadata)
        try:
            yield metadata
        finally:
            async with condition:
                self._active[activity_class] -= 1
                condition.notify_all()
            log_stage_event(
                logger, "release", "gpu_sharing.admission", **metadata
            )


_SCHEDULER: Optional[AgenticDeviceScheduler] = None
_COORDINATOR: Optional[GpuSharingCoordinator] = None
_SINGLETON_LOCK = threading.Lock()


def get_agentic_scheduler() -> AgenticDeviceScheduler:
    global _SCHEDULER
    with _SINGLETON_LOCK:
        if _SCHEDULER is None:
            _SCHEDULER = AgenticDeviceScheduler()
        return _SCHEDULER


def get_gpu_sharing_coordinator() -> GpuSharingCoordinator:
    global _COORDINATOR
    with _SINGLETON_LOCK:
        if _COORDINATOR is None:
            _COORDINATOR = GpuSharingCoordinator()
        return _COORDINATOR


def reset_scheduling_state() -> None:
    """Reset process-local policy state for isolated tests or experiment runs."""
    global _SCHEDULER, _COORDINATOR
    with _SINGLETON_LOCK:
        _SCHEDULER = None
        _COORDINATOR = None
