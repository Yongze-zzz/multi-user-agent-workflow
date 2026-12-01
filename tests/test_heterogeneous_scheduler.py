import asyncio
import threading
import time

from aag.scheduling.heterogeneous import (
    AgenticDeviceScheduler,
    GpuSharingCoordinator,
    get_agentic_scheduler,
    reset_scheduling_state,
)


class _Reasoner:
    def execute_prompt(self, _prompt, parse_json=True):
        assert parse_json is True
        return {"device": "cuda", "reason": "lower observed queue plus service"}


class _ReasonerFacade:
    def __init__(self):
        self.env = _Reasoner()


class _ConcurrentReasoner:
    def __init__(self):
        self._lock = threading.Lock()
        self.active = 0
        self.maximum_active = 0

    def execute_prompt(self, _prompt, parse_json=True):
        assert parse_json is True
        with self._lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        time.sleep(0.05)
        with self._lock:
            self.active -= 1
        return {"device": "cpu", "reason": "test"}


def test_explicit_device_bypasses_agentic_policy(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    scheduler = AgenticDeviceScheduler()
    decision = asyncio.run(
        scheduler.choose("pagerank", "cpu", reasoner=_Reasoner())
    )
    assert decision.device == "cpu"
    assert decision.source == "explicit"


def test_symmetric_probes_precede_llm_mapping(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    scheduler = AgenticDeviceScheduler()

    async def run():
        first = await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
        scheduler.observe(
            "pagerank",
            first,
            {"device": "cpu", "native_service_wall_s": 2.0},
            call_wall_s=2.1,
        )
        second = await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
        scheduler.observe(
            "pagerank",
            second,
            {
                "device": "cuda:0",
                "native_service_wall_s": 0.5,
                "gpu_graph_h2d_ms": 10.0,
                "gpu_kernel_ms": 100.0,
                "gpu_result_d2h_ms": 2.0,
            },
            call_wall_s=0.6,
        )
        third = await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
        return first, second, third

    first, second, third = asyncio.run(run())
    assert (first.device, second.device) == ("cpu", "cuda")
    assert first.probe_kind == second.probe_kind == "symmetric_probe"
    assert third.device == "cuda"
    assert third.source == "scheduler_llm"


def test_concurrent_initial_probes_reserve_opposite_devices(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    scheduler = AgenticDeviceScheduler()

    async def run():
        # Do not observe the first decision before requesting the second.  This
        # reproduces concurrent users reaching the scheduler together.
        first = await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
        second = await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
        return first, second

    first, second = asyncio.run(run())
    assert (first.device, second.device) == ("cpu", "cuda")
    assert first.source == second.source == "online_probe"
    assert second.monitor_snapshot["devices"]["cpu"]["inflight_probe_count"] == 1


def test_concurrent_probes_remain_balanced_until_both_devices_observed(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    scheduler = AgenticDeviceScheduler()

    async def run():
        decisions = [
            await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
            for _ in range(4)
        ]
        return decisions

    decisions = asyncio.run(run())
    assert [decision.device for decision in decisions] == [
        "cpu", "cuda", "cpu", "cuda"
    ]
    assert all(decision.source == "online_probe" for decision in decisions)


def test_abandoned_probe_releases_reservation(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    scheduler = AgenticDeviceScheduler()

    async def run():
        first = await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
        scheduler.abandon("pagerank", first, reason="synthetic failure")
        return await scheduler.choose("pagerank", "auto", reasoner=_Reasoner())

    second = asyncio.run(run())
    assert second.device == "cpu"
    assert second.monitor_snapshot["devices"]["cpu"]["inflight_probe_count"] == 0


def test_reset_scheduling_state_restarts_formal_probe_round(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    reset_scheduling_state()
    warmup_scheduler = get_agentic_scheduler()

    async def warmup():
        decision = await warmup_scheduler.choose(
            "pagerank", "auto", reasoner=_Reasoner()
        )
        warmup_scheduler.observe(
            "pagerank",
            decision,
            {"device": "cpu", "native_service_wall_s": 2.0},
            call_wall_s=2.0,
        )
        return decision

    warmup_decision = asyncio.run(warmup())
    assert warmup_decision.round_index == 1
    assert warmup_decision.device == "cpu"

    reset_scheduling_state()
    formal_scheduler = get_agentic_scheduler()
    formal_decision = asyncio.run(
        formal_scheduler.choose("pagerank", "auto", reasoner=_Reasoner())
    )
    assert formal_scheduler is not warmup_scheduler
    assert formal_decision.round_index == 1
    assert formal_decision.device == "cpu"
    assert formal_decision.source == "online_probe"
    reset_scheduling_state()


def test_scheduler_resolves_execute_prompt_from_reasoner_facade(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    scheduler = AgenticDeviceScheduler()

    async def run():
        first = await scheduler.choose("pagerank", "auto", reasoner=_ReasonerFacade())
        scheduler.observe(
            "pagerank", first, {"device": "cpu", "native_service_wall_s": 2.0},
            call_wall_s=2.0,
        )
        second = await scheduler.choose("pagerank", "auto", reasoner=_ReasonerFacade())
        scheduler.observe(
            "pagerank", second,
            {"device": "cuda:0", "native_service_wall_s": 0.5},
            call_wall_s=0.5,
        )
        return await scheduler.choose(
            "pagerank", "auto", reasoner=_ReasonerFacade()
        )

    decision = asyncio.run(run())
    assert decision.device == "cuda"
    assert decision.source == "scheduler_llm"


def test_independent_algorithms_do_not_share_one_scheduler_lock(monkeypatch):
    monkeypatch.setenv("YIGRAPH_HETERO_SCHEDULER", "agentic")
    monkeypatch.setenv("YIGRAPH_LLM_MAX_CONCURRENCY", "2")
    scheduler = AgenticDeviceScheduler()
    reasoner = _ConcurrentReasoner()

    async def prime(algorithm):
        first = await scheduler.choose(algorithm, "auto", reasoner=reasoner)
        scheduler.observe(
            algorithm, first, {"device": "cpu", "native_service_wall_s": 1.0},
            call_wall_s=1.0,
        )
        second = await scheduler.choose(algorithm, "auto", reasoner=reasoner)
        scheduler.observe(
            algorithm, second,
            {"device": "cuda:0", "native_service_wall_s": 0.5},
            call_wall_s=0.5,
        )

    async def run():
        await prime("pagerank")
        await prime("betweenness_centrality")
        return await asyncio.gather(
            scheduler.choose("pagerank", "auto", reasoner=reasoner),
            scheduler.choose("betweenness_centrality", "auto", reasoner=reasoner),
        )

    decisions = asyncio.run(run())
    assert all(decision.source == "scheduler_llm" for decision in decisions)
    assert reasoner.maximum_active == 2


def test_gust_is_inactive_for_separate_physical_gpus(monkeypatch):
    monkeypatch.setenv("YIGRAPH_GUST_ENABLED", "1")
    monkeypatch.setenv("YIGRAPH_GRAPH_PHYSICAL_GPU", "GPU-graph")
    monkeypatch.setenv("YIGRAPH_LLM_PHYSICAL_GPU", "GPU-llm")
    coordinator = GpuSharingCoordinator()

    async def run():
        async with coordinator.admit(
            owner="graph", activity_class="transfer_intensive"
        ) as metadata:
            return metadata

    metadata = asyncio.run(run())
    assert metadata["same_physical_gpu"] is False
    assert metadata["policy_active"] is False


def test_gust_records_cross_class_overlap_on_same_gpu(monkeypatch):
    monkeypatch.setenv("YIGRAPH_GUST_ENABLED", "1")
    monkeypatch.setenv("YIGRAPH_GRAPH_PHYSICAL_GPU", "GPU-shared")
    monkeypatch.setenv("YIGRAPH_LLM_PHYSICAL_GPU", "GPU-shared")
    monkeypatch.setenv("YIGRAPH_GUST_PAIR_WAIT_MS", "1")
    coordinator = GpuSharingCoordinator()

    async def run():
        async with coordinator.admit(
            owner="llm", activity_class="device_intensive"
        ):
            async with coordinator.admit(
                owner="graph", activity_class="transfer_intensive"
            ) as metadata:
                return metadata

    metadata = asyncio.run(run())
    assert metadata["policy_active"] is True
    assert metadata["opposite_active_at_start"] is True
