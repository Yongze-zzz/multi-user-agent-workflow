from __future__ import annotations

import json

import pytest

from scripts.run_multi_user_experiment import (
    DEFAULT_FINAL_ANSWER_NUM_PREDICT,
    DEFAULT_HISTORY_NUM_PREDICT,
    DEFAULT_MODEL,
    DEFAULT_PLANNER_NUM_PREDICT,
    FORMAL_REQUESTS_PER_USER,
    _balanced_cpu_groups,
    _formal_cases,
    _ollama_model_artifact,
    _smoke_case,
    _validate_figure1_workload,
    _validate_ollama_residency,
)


def test_model_defaults_and_artifact_provenance(tmp_path) -> None:
    assert DEFAULT_MODEL == "qwen3:4b-instruct-2507-q4_K_M"
    assert DEFAULT_PLANNER_NUM_PREDICT == 768
    assert DEFAULT_HISTORY_NUM_PREDICT == 768
    assert DEFAULT_FINAL_ANSWER_NUM_PREDICT == 512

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
                ]
            }
        ),
        encoding="utf-8",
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
                }
            }
        ),
        encoding="utf-8",
    )

    result = _ollama_model_artifact(models, DEFAULT_MODEL)
    assert result["resolved"] is True
    assert result["model_digest"] == "sha256:instruct-model"
    assert result["artifact_finetune"] == "Instruct"


def test_resource_groups_cover_48_physical_cores_without_overlap() -> None:
    topology = {
        0: tuple(range(0, 24)),
        1: tuple(range(24, 48)),
    }
    for users, expected_width in ((1, 48), (2, 24), (4, 12)):
        groups = _balanced_cpu_groups(users, topology)
        assert len(groups) == users
        assert {len(group) for group in groups} == {expected_width}
        assert sorted(cpu for group in groups for cpu in group) == list(range(48))
        assert len({cpu for group in groups for cpu in group}) == 48


def test_case_matrix_covers_static_agentic_and_gust_paths() -> None:
    assert FORMAL_REQUESTS_PER_USER == 12
    cases = _formal_cases(
        [1, 2, 4],
        3,
        {1: "cg", 2: "gg", 4: "gc"},
        FORMAL_REQUESTS_PER_USER,
    )
    assert len(cases) == 27
    assert {
        (case.users, case.repeat, case.strategy)
        for case in cases
    } == {
        (users, repeat, strategy)
        for users in (1, 2, 4)
        for repeat in (1, 2, 3)
        for strategy in ("best-static", "agentic", "gust-style")
    }

    static = _smoke_case(3, 1, "static", "gc")
    agentic = _smoke_case(3, 1, "agentic", "gc")
    gust = _smoke_case(3, 1, "gust-style", "gc")
    assert (static.pagerank_device, static.betweenness_device) == ("cuda", "cpu")
    assert not static.agentic and not static.gust
    assert agentic.agentic and not agentic.gust
    assert gust.gust and not gust.agentic


def test_workload_and_gpu_residency_guards(tmp_path) -> None:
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
    path.write_text(json.dumps(workload), encoding="utf-8")
    _validate_figure1_workload(path)

    workload["sessions"][2]["turns"].pop()
    path.write_text(json.dumps(workload), encoding="utf-8")
    with pytest.raises(ValueError, match="turns 1,2,3"):
        _validate_figure1_workload(path)

    with pytest.raises(RuntimeError, match="silently fell back"):
        _validate_ollama_residency(
            {"models": [{"size": 4_000_000_000, "size_vram": 0}]},
            999,
        )
    _validate_ollama_residency(
        {
            "models": [
                {"size": 4_000_000_000, "size_vram": 4_000_000_000}
            ]
        },
        999,
    )
