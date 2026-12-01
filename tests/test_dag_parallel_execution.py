"""Tests for bounded ready-set execution inside one request DAG."""

import asyncio
from types import MethodType

import pytest

from aag.engine.scheduler import Scheduler
from aag.models.graph_workflow_dag import GraphWorkflowDAG


def test_configure_dag_concurrency_validates_positive_integer():
    scheduler = Scheduler.__new__(Scheduler)

    scheduler.configure_dag_concurrency(2)
    assert scheduler.dag_max_concurrency == 2

    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            scheduler.configure_dag_concurrency(invalid)


def test_parallel_pipeline_overlaps_ready_steps_and_waits_for_dependencies():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.dag_max_concurrency = 2
    scheduler.dag = GraphWorkflowDAG()
    first = scheduler.dag.add_step("first")
    second = scheduler.dag.add_step("second")
    merge = scheduler.dag.add_step("merge")
    scheduler.dag.add_dependency(first, merge)
    scheduler.dag.add_dependency(second, merge)

    active = 0
    max_active = 0
    started: list[int] = []
    completed: list[int] = []

    async def fake_step_pipeline(
        self,
        global_round=0,
        *,
        step_ids=None,
        finalize=True,
    ):
        nonlocal active, max_active
        assert step_ids is not None and len(step_ids) == 1
        step_id = step_ids[0]
        self.dag.set_running(step_id)
        started.append(step_id)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        completed.append(step_id)
        self.dag.set_success(step_id)
        return {str(step_id): {"step_id": step_id}}

    async def fake_finalize(self, blocks):
        return blocks

    scheduler._run_algorithm_pipeline2 = MethodType(fake_step_pipeline, scheduler)
    scheduler._finalize_algorithm_pipeline = MethodType(fake_finalize, scheduler)

    result = asyncio.run(scheduler._run_algorithm_pipeline_parallel())

    assert max_active == 2
    assert set(started[:2]) == {first, second}
    assert started[2] == merge
    assert completed.index(first) < started.index(merge)
    assert completed.index(second) < started.index(merge)
    assert set(result) == {str(first), str(second), str(merge)}

