from __future__ import annotations

import pytest

from scripts.run_continuous_multi_user import _validation_run_timeout_s


def test_validation_timeout_covers_sequential_requests_per_client() -> None:
    assert _validation_run_timeout_s(
        requests_per_client=24,
        request_timeout_s=900.0,
    ) == 21630.0


@pytest.mark.parametrize(
    ("requests_per_client", "request_timeout_s"),
    [(0, 900.0), (1, 0.0)],
)
def test_validation_timeout_rejects_non_positive_inputs(
    requests_per_client: int,
    request_timeout_s: float,
) -> None:
    with pytest.raises(ValueError):
        _validation_run_timeout_s(
            requests_per_client=requests_per_client,
            request_timeout_s=request_timeout_s,
        )
