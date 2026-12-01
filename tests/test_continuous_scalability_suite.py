import json

import pytest

from scripts.run_continuous_scalability_suite import _freeze_duration


def _prerun(tmp_path, users, throughput):
    run_dir = tmp_path / f"N{users}"
    run_dir.mkdir()
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "N": users,
                "throughput_req_s": throughput,
                "throughput_req_min": throughput * 60,
                "latency_mean_s": None,
                "latency_success_rate": 0.0 if throughput == 0 else 1.0,
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_freeze_duration_rejects_any_zero_short_prerun(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    with pytest.raises(RuntimeError, match=r"zero successful throughput at N=\[16\]"):
        _freeze_duration(
            root,
            [_prerun(tmp_path, 1, 0.025), _prerun(tmp_path, 16, 0.0)],
        )


def test_freeze_duration_rejects_all_zero_short_preruns(tmp_path):
    root = tmp_path / "results"
    root.mkdir()

    with pytest.raises(RuntimeError, match="all preruns"):
        _freeze_duration(root, [_prerun(tmp_path, 16, 0.0)])
