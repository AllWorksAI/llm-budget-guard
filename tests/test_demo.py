"""The offline demo."""

from __future__ import annotations

import pytest

from llm_budget_guard.demo import explain, run_demo


@pytest.mark.parametrize(("calls", "workers"), [(8, 4), (20, 1), (20, 4), (33, 8), (3, 16)])
def test_demo_accounts_for_every_call(calls: int, workers: int) -> None:
    report = run_demo(calls=calls, workers=workers, latency_s=0)
    assert report["succeeded"] + report["blocked"] == calls
    assert report["within_budget"]
    assert report["reserved_micros"] == 0
    assert report["spent_micros"] == sum(row["cost_micros"] for row in report["models"])
    assert report["spent_micros"] + report["remaining_micros"] == report["budget_micros"]
    assert report["released_micros"] == report["estimated_micros"] - report["actual_micros"] >= 0


@pytest.mark.parametrize("calls", [8, 12, 20])
def test_default_budget_shows_blocking_and_failure_fallback(calls: int) -> None:
    report = run_demo(calls=calls, workers=4, latency_s=0)
    assert report["succeeded"] > 0
    assert report["blocked"] > 0
    assert report["fallbacks_after_failure"] > 0


def test_ample_budget_blocks_nothing_and_every_seventh_call_fails_over() -> None:
    report = run_demo(calls=21, workers=4, budget_micros=10_000_000, latency_s=0)
    assert (report["blocked"], report["fallbacks_after_denial"]) == (0, 0)
    assert report["fallbacks_after_failure"] == 3
    assert "21 of 21 calls ran, 3 of them on the backup model" in explain(report)


def test_zero_budget_blocks_everything() -> None:
    report = run_demo(calls=5, workers=2, budget_micros=0, latency_s=0)
    assert (report["succeeded"], report["blocked"], report["spent_micros"]) == (0, 5, 0)


def test_seed_controls_the_result() -> None:
    assert run_demo(seed=1, latency_s=0) == run_demo(seed=1, latency_s=0)
    assert run_demo(seed=1, latency_s=0) != run_demo(seed=2, latency_s=0)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        run_demo(calls=0)
