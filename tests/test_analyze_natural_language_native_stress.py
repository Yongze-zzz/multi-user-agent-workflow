import json

import pytest

from scripts.analyze_natural_language_native_stress import (
    summarize_external_resources,
)


def test_external_monitor_samples_are_correlated_to_request_case() -> None:
    events = [
        {
            "event": "start",
            "stage": "request.total",
            "request_id": "native-nl-2u-u1-r1",
            "timestamp_ns": 10_000_000_000,
        },
        {
            "event": "end",
            "stage": "request.total",
            "request_id": "native-nl-2u-u1-r1",
            "timestamp_ns": 20_000_000_000,
        },
    ]
    row = {
        "timestamp_utc": "1970-01-01T00:00:15+00:00",
        "host_cpu_percent": "25",
        "process_tree_cpu_percent": "450",
        "process_tree_cpu_percent_of_machine": "11.25",
        "process_tree_rss_bytes": str(2 * 1024 * 1024),
        "process_tree_thread_count": "17",
        "logical_gpu_map_json": json.dumps([{"physical_index": 1}]),
        "processes_json": json.dumps([{"pid": 123}]),
        "gpus_json": json.dumps(
            [
                {"physical_index": 0, "utilization_gpu_percent": 99},
                {
                    "physical_index": 1,
                    "utilization_gpu_percent": 60,
                    "memory_used_mib": 13000,
                    "power_w": 180,
                    "temperature_c": 65,
                    "compute_processes": [
                        {"pid": 123, "process_name": "python", "used_memory_mib": 250},
                        {
                            "pid": 456,
                            "process_name": "llama-server",
                            "used_memory_mib": 12000,
                        },
                    ],
                },
            ]
        ),
    }

    summaries = summarize_external_resources([row], events)

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["phase"] == "case.2u.rep1"
    assert summary["case_users"] == 2
    assert summary["repetition"] == 1
    assert summary["yigraph_cpu_cores_mean"] == pytest.approx(4.5)
    assert summary["gpu_device_util_percent_mean"] == pytest.approx(60)
    assert summary["yigraph_gpu_memory_mib_mean"] == pytest.approx(250)
    assert summary["ollama_gpu_device_util_percent_mean"] == pytest.approx(60)
    assert summary["ollama_gpu_memory_mib_mean"] == pytest.approx(12000)


def test_external_monitor_samples_outside_formal_cases_are_ignored() -> None:
    events = [
        {
            "event": "start",
            "stage": "request.total",
            "request_id": "native-nl-1u-u1-r1",
            "timestamp_ns": 10_000_000_000,
        },
        {
            "event": "end",
            "stage": "request.total",
            "request_id": "native-nl-1u-u1-r1",
            "timestamp_ns": 20_000_000_000,
        },
    ]
    rows = [{"timestamp_utc": "1970-01-01T00:00:30+00:00"}]

    assert summarize_external_resources(rows, events) == []
