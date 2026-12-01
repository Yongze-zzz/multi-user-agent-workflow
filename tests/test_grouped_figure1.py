from __future__ import annotations

import json

from scripts.analyze_grouped_figure1 import _partition_request_wall
import pytest

from scripts.run_grouped_figure1 import (
    DEFAULT_FINAL_ANSWER_NUM_PREDICT,
    DEFAULT_HISTORY_NUM_PREDICT,
    DEFAULT_MODEL,
    DEFAULT_PLANNER_NUM_PREDICT,
    _balanced_cpu_groups,
    _formal_cases,
    _ollama_model_artifact,
    _smoke_case,
    _whole_gpu_assignments,
    _whole_gpu_cpu_groups,
    _validate_figure1_workload,
    _validate_ollama_residency,
    FORMAL_REQUESTS_PER_USER,
)


def test_grouped_figure1_defaults_use_validated_non_thinking_model() -> None:
    assert DEFAULT_MODEL == "qwen3:4b-instruct-2507-q4_K_M"
    assert DEFAULT_PLANNER_NUM_PREDICT == 768
    assert DEFAULT_HISTORY_NUM_PREDICT == 768
    assert DEFAULT_FINAL_ANSWER_NUM_PREDICT == 512


def test_ollama_artifact_provenance_resolves_tag_and_metadata(tmp_path) -> None:
    models = tmp_path / "models"
    manifest_blob = models / "blobs" / "sha256-manifest"
    manifest_blob.parent.mkdir(parents=True)
    manifest_blob.write_text(
        json.dumps(
            {
                "runner": "llamacpp",
                "format": "gguf",
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:model",
                        "size": 123,
                    }
                ],
            }
        )
    )
    tag = models / "manifests-v2/ollama.com/library/qwen3/4b"
    tag.parent.mkdir(parents=True)
    tag.symlink_to(manifest_blob)
    metadata = models / "metadata/sha256-model.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps(
            {
                "ollama_version": "0.40.13",
                "kv": {
                    "general.name": "Qwen3 4B Thinking 2507",
                    "general.finetune": "Thinking",
                    "general.parameter_count": 4_022_468_096,
                },
            }
        )
    )

    result = _ollama_model_artifact(models, "qwen3:4b")
    assert result["resolved"] is True
    assert result["model_digest"] == "sha256:model"
    assert result["artifact_name"] == "Qwen3 4B Thinking 2507"
    assert result["artifact_finetune"] == "Thinking"


def test_ollama_artifact_provenance_supports_registry_manifest_layout(tmp_path) -> None:
    models = tmp_path / "models"
    tag = (
        models
        / "manifests/registry.ollama.ai/library/qwen3/"
        "4b-instruct-2507-q4_K_M"
    )
    tag.parent.mkdir(parents=True)
    tag.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:instruct-model",
                        "size": 456,
                    }
                ],
            }
        )
    )
    metadata = models / "metadata/sha256-instruct-model.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps(
            {
                "kv": {
                    "general.name": "Qwen3 4B Instruct 2507",
                    "general.finetune": "Instruct",
                    "general.parameter_count": 4_022_468_096,
                },
            }
        )
    )

    result = _ollama_model_artifact(
        models, "qwen3:4b-instruct-2507-q4_K_M"
    )
    assert result["resolved"] is True
    assert result["model_digest"] == "sha256:instruct-model"
    assert result["artifact_finetune"] == "Instruct"
    assert "registry.ollama.ai" in result["manifest_path"]


def test_balanced_groups_are_disjoint_equal_and_cover_frozen_budget() -> None:
    for users in (1, 2, 4):
        groups = _balanced_cpu_groups(users)
        assert len(groups) == users
        assert len({len(group) for group in groups}) == 1
        assert sorted(cpu for group in groups for cpu in group) == list(range(32))
        assert sum(bool(set(left) & set(right)) for left in groups for right in groups if left != right) == 0


def test_whole_gpu_groups_are_disjoint_and_follow_numa_layout() -> None:
    gpu_uuids = [f"GPU-{index}" for index in range(4)]
    expected_cpu_budget = list(range(0, 16)) + list(range(20, 36))
    for users in (1, 2, 4):
        cpu_groups = _whole_gpu_cpu_groups(users)
        gpu_groups = _whole_gpu_assignments(users, gpu_uuids)
        assert len(cpu_groups) == len(gpu_groups) == users
        assert sorted(cpu for group in cpu_groups for cpu in group) == expected_cpu_budget
        assert sorted(gpu for group in gpu_groups for gpu in group) == gpu_uuids
        assert len({len(group) for group in cpu_groups}) == 1
    assert _whole_gpu_cpu_groups(2) == [tuple(range(16)), tuple(range(20, 36))]
    assert _whole_gpu_assignments(2, gpu_uuids) == [
        ("GPU-0", "GPU-1"),
        ("GPU-2", "GPU-3"),
    ]


def test_formal_matrix_has_all_three_policies_for_each_n_and_repeat() -> None:
    assert FORMAL_REQUESTS_PER_USER == 12
    cases = _formal_cases(
        [1, 2, 4], 3, {1: "cg", 2: "gg", 4: "gc"}, FORMAL_REQUESTS_PER_USER
    )
    assert len(cases) == 27
    assert {
        (case.users, case.repeat, case.strategy)
        for case in cases
    } == {
        (n, repeat, strategy)
        for n in (1, 2, 4)
        for repeat in (1, 2, 3)
        for strategy in ("best-static", "agentic", "gust-style")
    }


def test_smoke_case_can_exercise_each_real_policy_path() -> None:
    static = _smoke_case(3, 1, "static", "gc")
    agentic = _smoke_case(3, 1, "agentic", "gc")
    gust = _smoke_case(3, 1, "gust-style", "gc")
    assert (static.pagerank_device, static.betweenness_device) == ("cuda", "cpu")
    assert not static.agentic and not static.gust
    assert (agentic.pagerank_device, agentic.betweenness_device) == ("auto", "auto")
    assert agentic.agentic and not agentic.gust
    assert (gust.pagerank_device, gust.betweenness_device) == ("cuda", "cpu")
    assert gust.gust and not gust.agentic


def test_figure1_workload_requires_abcd_three_turn_sessions(tmp_path) -> None:
    workload = {
        "sessions": [
            {
                "user_type": user_type,
                "turns": [{"turn_id": turn} for turn in (1, 2, 3)],
            }
            for user_type in ("A", "B", "C", "D")
        ]
    }
    path = tmp_path / "workload.json"
    path.write_text(json.dumps(workload))
    _validate_figure1_workload(path)
    workload["sessions"][2]["turns"].pop()
    path.write_text(json.dumps(workload))
    with pytest.raises(ValueError, match="turns 1,2,3"):
        _validate_figure1_workload(path)


def test_ollama_residency_rejects_silent_cpu_fallback() -> None:
    with pytest.raises(RuntimeError, match="silently fell back"):
        _validate_ollama_residency(
            {"models": [{"size": 4_000_000_000, "size_vram": 0}]}, 999
        )
    _validate_ollama_residency(
        {"models": [{"size": 4_000_000_000, "size_vram": 4_000_000_000}]}, 999
    )


def test_request_breakdown_is_disjoint_and_preserves_measured_wall_time() -> None:
    request = {
        "request_id": "r1",
        "submit_timestamp_ns": "0",
        "end_timestamp_ns": str(10_000_000_000),
        "status": "success",
    }
    events = [
        {
            "request_id": "r1",
            "stage": "llm.provider",
            "event": "end",
            "operation": "build_dag_from_query",
            "timestamp_ns": 4_000_000_000,
            "wall_s": 3.0,
        },
        {
            "request_id": "r1",
            "stage": "compute.kernel_metrics",
            "event": "metric",
            "algorithm": "run_pagerank",
            "step_id": "1",
            "timestamp_ns": 5_000_000_000,
            "native_execution_started_ns": 3_000_000_000,
            "native_execution_ended_ns": 5_000_000_000,
            "native_admission_wait_s": 1.0,
        },
        {
            "request_id": "r1",
            "stage": "llm.slot",
            "event": "acquired",
            "slot_requested_ns": 0,
            "slot_acquired_ns": 1_000_000_000,
        },
    ]
    result = _partition_request_wall(request, events)
    assert result["business_llm_s"] == 3.0
    # Graph overlaps the business LLM from 3s to 4s and is counted only from 4s to 5s.
    assert result["graph_compute_s"] == 1.0
    assert result["queue_s"] == 1.0
    assert result["other_s"] == 5.0
    assert result["breakdown_sum_s"] == result["latency_s"] == 10.0
    assert result["alignment_error_s"] == 0.0
