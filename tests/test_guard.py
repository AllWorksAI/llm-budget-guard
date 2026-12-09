"""BudgetGuard behaviour."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from helpers import PRICES, FakeClock, make_config, openai_response, us
from llm_budget_guard import (
    AllCandidatesFailed,
    BudgetExceeded,
    BudgetGuard,
    ConfigurationError,
    LBGError,
    LedgerError,
    Usage,
    UsageError,
)


class Recorder:
    """Request callable that logs its calls and replays scripted outcomes."""

    def __init__(self, *outcomes: Any) -> None:
        self.calls: list[str] = []
        self._outcomes = list(outcomes)

    def __call__(self, provider: str, model: str) -> Any:
        self.calls.append(f"{provider}/{model}")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def outcomes(attempts: tuple[Any, ...]) -> list[tuple[str, str]]:
    return [(attempt.model, attempt.outcome) for attempt in attempts]


# -- normal operation -----------------------------------------------------


def test_normal_call_books_actual_cost(guard: BudgetGuard, clock: FakeClock) -> None:
    response = openai_response(100, 50, cached=40)

    def request(provider: str, model: str) -> Any:
        assert guard.remaining().reserved_micros == 120 + 2 * 60, "estimate is held in flight"
        clock.advance(seconds=1.5)
        return response

    result = guard.call(
        provider="acme",
        model="large",
        request=request,
        estimate_input_tokens=120,
        max_output_tokens=60,
        tags={"team": "search"},
    )
    assert result.value is response
    assert result.usage == Usage(60, 50, 40)
    assert result.cost_micros == 60 + 100 + 20
    assert outcomes(result.attempts) == [("large", "ok")]
    assert result.attempts[0].cost_micros == 180

    [record] = guard.records()
    assert record.id == result.reservation_id
    assert (record.status, record.error, record.fallback_index) == ("settled", None, 0)
    assert (record.cost_micros, record.estimated_micros) == (180, 240)
    assert record.latency_ms == 1500
    assert record.settled_us - record.started_us == 1_500_000
    assert record.tags == {"team": "search"}


def test_usage_aggregates_per_model_and_task(guard: BudgetGuard) -> None:
    for model, task, tokens in [("large", "a", 100), ("large", "b", 200), ("small", "a", 1000)]:
        guard.call(
            task=task,
            provider="acme",
            model=model,
            request=Recorder(openai_response(tokens, 0)),
            estimate_input_tokens=tokens,
            max_output_tokens=0,
        )
    report = guard.usage()
    assert [(row.key, row.calls, row.input_tokens, row.cost_micros) for row in report.by_model] == [
        ("acme/large", 2, 300, 300),
        ("acme/small", 1, 1000, 100),
    ]
    assert {row.key: row.cost_micros for row in report.by_task} == {"a": 200, "b": 200}
    assert report.by_model[0].share == pytest.approx(0.75)
    assert (report.total.calls, report.total.cost_micros) == (3, 400)
    assert guard.usage(task="b").total.cost_micros == 200
    assert [record.task for record in guard.records(task="a")] == ["a", "a"]


def test_estimate_uses_default_output_limit_and_callable_tokens(
    tmp_path: Path, clock: FakeClock
) -> None:
    config = make_config(tmp_path, default_max_output_tokens=7)
    with BudgetGuard(config, clock=clock) as guard:
        assert guard.estimate("acme", "large", input_tokens=10) == 10 + 14
        assert guard.estimate("acme", "large", input_tokens=10, max_output_tokens=0) == 10
        seen = []

        def count(provider: str, model: str) -> int:
            seen.append((provider, model))
            return 33

        guard.call(
            provider="acme",
            model="large",
            request=Recorder(openai_response(1, 1)),
            estimate_input_tokens=count,
        )
        assert seen == [("acme", "large")]
        assert guard.records()[0].estimated_micros == 33 + 14


# -- denial ---------------------------------------------------------------


def test_budget_exceeded_blocks_before_request_is_invoked(guard: BudgetGuard) -> None:
    request = Recorder()
    with pytest.raises(BudgetExceeded) as caught:
        guard.call(
            provider="acme",
            model="large",
            request=request,
            estimate_input_tokens=1001,
            max_output_tokens=0,
        )
    assert request.calls == []
    assert guard.records() == []
    assert guard.remaining().reserved_micros == 0
    denial = caught.value
    assert (denial.provider, denial.model, denial.scope) == ("acme", "large", "daily")
    assert (denial.estimated_micros, denial.limit_micros) == (1001, 1000)
    assert outcomes(denial.attempts) == [("large", "blocked")]


def test_check_reports_numbers_without_reserving(guard: BudgetGuard) -> None:
    guard.reserve("acme", "large", input_tokens=300, max_output_tokens=0)
    held = guard.reserve("acme", "large", input_tokens=200, max_output_tokens=0)
    guard.settle(held, Usage(200, 0))

    allowed = guard.check("acme", "large", input_tokens=500, max_output_tokens=0)
    assert allowed.allowed
    assert allowed.reason == "within budget"
    assert (allowed.spent_micros, allowed.reserved_micros) == (200, 300)
    assert (allowed.day_remaining_micros, allowed.month_remaining_micros) == (500, None)

    denied = guard.check("acme", "large", input_tokens=501, max_output_tokens=0)
    assert not denied.allowed
    assert "daily budget exceeded" in denied.reason
    assert guard.remaining().reserved_micros == 300


def test_zero_budget_blocks_and_no_budget_allows(tmp_path: Path, clock: FakeClock) -> None:
    with BudgetGuard(make_config(tmp_path, daily_budget_micros=0), clock=clock) as guard:
        assert not guard.check("acme", "large", input_tokens=1, max_output_tokens=0).allowed
    with BudgetGuard(make_config(tmp_path, daily_budget_micros=None), clock=clock) as guard:
        guard.reserve("acme", "large", input_tokens=10**9, max_output_tokens=0)
        assert guard.remaining().day_remaining_micros is None


# -- estimate versus actual -----------------------------------------------


def test_actual_above_estimate_books_overrun_and_blocks_next_call(guard: BudgetGuard) -> None:
    result = guard.call(
        provider="acme",
        model="large",
        request=Recorder(openai_response(1500, 0)),
        estimate_input_tokens=100,
        max_output_tokens=0,
    )
    assert result.cost_micros == 1500
    snapshot = guard.remaining()
    assert (snapshot.spent_micros, snapshot.day_remaining_micros) == (1500, -500)
    request = Recorder()
    with pytest.raises(BudgetExceeded):
        guard.call(
            provider="acme",
            model="large",
            request=request,
            estimate_input_tokens=1,
            max_output_tokens=0,
        )
    assert request.calls == []


def test_actual_below_estimate_releases_the_difference(guard: BudgetGuard) -> None:
    held = guard.reserve("acme", "large", input_tokens=900, max_output_tokens=0)
    assert not guard.check("acme", "large", input_tokens=800, max_output_tokens=0).allowed
    guard.settle(held, Usage(200, 0))
    assert guard.remaining().day_remaining_micros == 800
    guard.reserve("acme", "large", input_tokens=800, max_output_tokens=0)


# -- fallback -------------------------------------------------------------


def test_failure_falls_back_and_leaves_no_reservation(guard: BudgetGuard) -> None:
    request = Recorder(TimeoutError("secret prompt text"), openai_response(100, 0))
    result = guard.call(
        task="chat", request=request, estimate_input_tokens=100, max_output_tokens=10
    )
    assert request.calls == ["acme/large", "acme/small"]
    assert (result.provider, result.model, result.cost_micros) == ("acme", "small", 10)
    assert outcomes(result.attempts) == [("large", "failed"), ("small", "ok")]
    assert result.attempts[0].error == "TimeoutError"
    assert guard.ledger.reservations() == []

    by_model = {record.model: record for record in guard.records()}
    failed = by_model["large"]
    assert (failed.status, failed.error, failed.cost_micros) == ("failed", "TimeoutError", 0)
    assert "secret" not in repr(guard.records()), "exception messages are never stored"
    assert (by_model["small"].fallback_index, by_model["small"].task) == (1, "chat")
    assert guard.usage().total.calls == 1
    assert guard.usage().total.failed_calls == 1


def test_blocked_primary_falls_back_to_cheaper_model(guard: BudgetGuard) -> None:
    request = Recorder(openai_response(2000, 0))
    result = guard.call(
        task="chat", request=request, estimate_input_tokens=2000, max_output_tokens=0
    )
    assert request.calls == ["acme/small"]
    assert outcomes(result.attempts) == [("large", "blocked"), ("small", "ok")]
    assert "daily budget exceeded" in (result.attempts[0].error or "")


def test_all_candidates_blocked_raises_budget_exceeded(guard: BudgetGuard) -> None:
    request = Recorder()
    with pytest.raises(BudgetExceeded, match="all 2 candidates blocked") as caught:
        guard.call(task="chat", request=request, estimate_input_tokens=20_000, max_output_tokens=0)
    assert request.calls == []
    assert outcomes(caught.value.attempts) == [("large", "blocked"), ("small", "blocked")]
    assert [denial.estimated_micros for denial in caught.value.denials] == [20_000, 2_000]


def test_all_candidates_failed_chains_the_last_exception(guard: BudgetGuard) -> None:
    last = ConnectionError("second")
    with pytest.raises(AllCandidatesFailed) as caught:
        guard.call(
            task="chat",
            request=Recorder(TimeoutError("first"), last),
            estimate_input_tokens=1,
            max_output_tokens=0,
        )
    assert caught.value.__cause__ is last
    assert outcomes(caught.value.attempts) == [("large", "failed"), ("small", "failed")]
    assert guard.remaining().spent_micros == guard.remaining().reserved_micros == 0


def test_mixed_denial_and_failure_reports_the_failure(guard: BudgetGuard) -> None:
    error = TimeoutError()
    with pytest.raises(AllCandidatesFailed) as caught:
        guard.call(
            task="chat", request=Recorder(error), estimate_input_tokens=2000, max_output_tokens=0
        )
    assert caught.value.__cause__ is error
    assert outcomes(caught.value.attempts) == [("large", "blocked"), ("small", "failed")]


def test_keyboard_interrupt_releases_and_propagates(guard: BudgetGuard) -> None:
    request = Recorder(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        guard.call(task="chat", request=request, estimate_input_tokens=1, max_output_tokens=0)
    assert request.calls == ["acme/large"], "no fallback after an interrupt"
    assert guard.ledger.reservations() == []


def test_unknown_price_in_chain_is_not_skipped(tmp_path: Path, clock: FakeClock) -> None:
    config = make_config(tmp_path, fallbacks={"chat": ("acme/unknown", "acme/small")})
    request = Recorder()
    with (
        BudgetGuard(config, clock=clock) as guard,
        pytest.raises(ConfigurationError, match="acme/unknown"),
    ):
        guard.call(task="chat", request=request, estimate_input_tokens=1)
    assert request.calls == []


def test_unknown_price_is_free_without_strict_pricing(tmp_path: Path, clock: FakeClock) -> None:
    with BudgetGuard(make_config(tmp_path, strict_pricing=False), clock=clock) as guard:
        check = guard.check("acme", "unknown", input_tokens=10**6)
        assert (check.allowed, check.estimated_micros) == (True, 0)
        assert "treated as free" in check.reason


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "needs a task or a provider"),
        ({"provider": "acme"}, "given together"),
        ({"task": "nope"}, r"no fallback chain for task 'nope' \(configured: chat\)"),
        ({"provider": "acme", "model": "large", "extract": "xml"}, "unknown extractor 'xml'"),
        ({"provider": "", "model": "large"}, "provider/model"),
    ],
)
def test_invalid_call_arguments(
    guard: BudgetGuard, arguments: dict[str, Any], message: str
) -> None:
    request = Recorder()
    with pytest.raises(ConfigurationError, match=message):
        guard.call(request=request, estimate_input_tokens=1, **arguments)
    assert request.calls == []


@pytest.mark.parametrize("tokens", [-1, 1.5, True, None])
def test_invalid_token_counts_are_rejected_before_the_request(
    guard: BudgetGuard, tokens: Any
) -> None:
    request = Recorder()
    with pytest.raises(UsageError, match="input_tokens"):
        guard.call(task="chat", request=request, estimate_input_tokens=tokens)
    with pytest.raises(UsageError, match="max_output_tokens"):
        guard.estimate("acme", "large", input_tokens=1, max_output_tokens=-1)
    assert request.calls == []


def test_tags_must_be_strings(guard: BudgetGuard) -> None:
    with pytest.raises(TypeError, match="tags"):
        guard.call(
            task="chat",
            request=Recorder(),
            estimate_input_tokens=1,
            tags={"a": 1},  # type: ignore[dict-item]
        )


# -- unknown usage --------------------------------------------------------


def _broken_extractor(_: Any) -> Usage:
    raise KeyError("tokens")


@pytest.mark.parametrize(
    ("response", "extract", "error"),
    [
        ({"choices": []}, "auto", "UsageError"),
        (openai_response(1, 1), "gemini", "UsageError"),
        ("anything", _broken_extractor, "KeyError"),
        ("anything", lambda _: {"input": 1}, "UsageError"),
    ],
)
def test_unknown_usage_books_the_estimate_as_unreconciled(
    guard: BudgetGuard, response: Any, extract: Any, error: str
) -> None:
    result = guard.call(
        provider="acme",
        model="large",
        request=Recorder(response),
        estimate_input_tokens=100,
        max_output_tokens=50,
        extract=extract,
    )
    assert result.value is response
    assert (result.usage, result.cost_micros) == (None, 200)
    assert outcomes(result.attempts) == [("large", "usage_unreconciled")]
    [record] = guard.records()
    assert (record.status, record.cost_micros, record.error) == ("unreconciled", 200, error)
    assert guard.usage().total.unreconciled_calls == 1
    assert guard.remaining().spent_micros == 200


def test_custom_extractor(guard: BudgetGuard) -> None:
    result = guard.call(
        provider="acme",
        model="large",
        request=Recorder((11, 4)),
        estimate_input_tokens=20,
        max_output_tokens=10,
        extract=lambda value: Usage(*value),
    )
    assert (result.usage, result.cost_micros) == (Usage(11, 4), 19)


def test_keyboard_interrupt_in_extractor_settles_unreconciled(guard: BudgetGuard) -> None:
    def extract(_: Any) -> Usage:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        guard.call(
            provider="acme",
            model="large",
            request=Recorder(openai_response(1, 1)),
            estimate_input_tokens=100,
            max_output_tokens=50,
            extract=extract,
        )
    assert guard.ledger.reservations() == []
    [record] = guard.records()
    assert (record.status, record.cost_micros, record.estimated_micros) == (
        "unreconciled",
        200,
        200,
    )
    assert record.error == "KeyboardInterrupt"


# -- manual reservation lifecycle -----------------------------------------


def test_settling_without_usage_never_records_zero(guard: BudgetGuard) -> None:
    held = guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
    record = guard.settle(held, None)
    assert (record.status, record.cost_micros) == ("unreconciled", 100)


def test_failed_call_with_known_usage_is_charged(guard: BudgetGuard) -> None:
    held = guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
    record = guard.settle(held, Usage(40, 0), status="failed", error="Timeout", latency_ms=12)
    assert (record.status, record.cost_micros, record.latency_ms) == ("failed", 40, 12)


@pytest.mark.parametrize("method", ["reserve", "charge"])
def test_context_left_without_settle_is_abandoned(guard: BudgetGuard, method: str) -> None:
    with getattr(guard, method)("acme", "large", input_tokens=100, task="t") as held:
        assert guard.remaining().reserved_micros == held.estimated_micros > 0
    [record] = guard.records()
    assert (record.id, record.status, record.cost_micros) == (held.id, "abandoned", 0)
    assert (record.task, record.error) == ("t", None)
    assert guard.ledger.reservations() == []


def test_context_left_by_exception_is_abandoned_and_propagates(guard: BudgetGuard) -> None:
    with (
        pytest.raises(RuntimeError, match="boom"),
        guard.charge("acme", "large", input_tokens=100),
    ):
        raise RuntimeError("boom")
    [record] = guard.records()
    assert (record.status, record.error) == ("abandoned", "RuntimeError")


def test_context_left_by_usage_error_books_the_estimate(guard: BudgetGuard) -> None:
    with (
        pytest.raises(UsageError),
        guard.charge("acme", "large", input_tokens=100, max_output_tokens=0),
    ):
        raise UsageError("no usage in response")
    [record] = guard.records()
    assert (record.status, record.cost_micros) == ("unreconciled", 100)


def test_explicit_settlement_is_kept_on_exit(guard: BudgetGuard) -> None:
    with guard.charge("acme", "large", input_tokens=100) as held:
        guard.settle(held, Usage(10, 0))
    [record] = guard.records()
    assert (record.status, record.cost_micros) == ("settled", 10)
    with pytest.raises(LedgerError, match="already settled"):
        guard.settle(held, Usage(10, 0))


def test_rejected_settlement_keeps_the_reservation(guard: BudgetGuard) -> None:
    """A botched settle() must not be turned into a free, abandoned call."""
    with (
        pytest.raises(UsageError),
        guard.charge("acme", "large", input_tokens=100, max_output_tokens=0) as held,
    ):
        guard.settle(held, {"input": 1})  # type: ignore[arg-type]
    assert guard.records() == []
    assert guard.remaining().reserved_micros == 100
    with pytest.raises(ValueError, match="status"):
        guard.settle(held, None, status="done")
    guard.settle(held, Usage(100, 0))


# -- windows --------------------------------------------------------------


def _spend(guard: BudgetGuard, tokens: int) -> None:
    held = guard.reserve("acme", "large", input_tokens=tokens, max_output_tokens=0)
    guard.settle(held, Usage(tokens, 0))


def test_daily_window_resets_at_the_utc_day_boundary(tmp_path: Path) -> None:
    clock = FakeClock(us(2025, 3, 10, 23, 59, 59))
    with BudgetGuard(make_config(tmp_path), clock=clock) as guard:
        _spend(guard, 1000)
        with pytest.raises(BudgetExceeded):
            _spend(guard, 1)
        clock.advance(seconds=1)
        snapshot = guard.remaining()
        assert (snapshot.spent_micros, snapshot.month_spent_micros) == (0, 1000)
        assert snapshot.day_window == (us(2025, 3, 11), us(2025, 3, 12))
        _spend(guard, 1000)


def test_monthly_window_resets_at_the_month_boundary(tmp_path: Path) -> None:
    clock = FakeClock(us(2025, 3, 30, 12))
    config = make_config(tmp_path, monthly_budget_micros=1500)
    with BudgetGuard(config, clock=clock) as guard:
        _spend(guard, 1000)
        clock.advance(seconds=86_400)
        with pytest.raises(BudgetExceeded) as caught:
            _spend(guard, 600)
        assert caught.value.scope == "monthly"
        clock.advance(seconds=43_200)
        assert clock() == us(2025, 4, 1)
        _spend(guard, 1000)
        assert guard.remaining().month_spent_micros == 1000


def test_call_spanning_midnight_stays_in_the_day_that_admitted_it(tmp_path: Path) -> None:
    clock = FakeClock(us(2025, 3, 10, 23, 59, 59))
    with BudgetGuard(make_config(tmp_path), clock=clock) as guard:
        held = guard.reserve("acme", "large", input_tokens=900, max_output_tokens=0)
        clock.advance(seconds=2)
        _spend(guard, 1000)
        guard.settle(held, Usage(900, 0))
        assert guard.remaining().spent_micros == 1000
        assert guard.usage(until_us=us(2025, 3, 11)).total.cost_micros == 900


def test_call_settled_after_month_boundary_counts_in_reservation_month(
    tmp_path: Path, clock: FakeClock
) -> None:
    clock.now_us = us(2025, 3, 31, 23, 59, 59)
    with BudgetGuard(make_config(tmp_path), clock=clock) as guard:
        held = guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
        clock.advance(seconds=2)
        record = guard.settle(held, Usage(100, 0))
        assert record.started_us == held.created_us
        march = guard.usage(since_us=us(2025, 3, 1), until_us=us(2025, 4, 1))
        april = guard.usage(since_us=us(2025, 4, 1), until_us=us(2025, 5, 1))
        assert march.total.cost_micros == 100
        assert april.total.cost_micros == 0


def test_two_guards_on_one_file_share_the_budget(tmp_path: Path, clock: FakeClock) -> None:
    config = make_config(tmp_path)
    with BudgetGuard(config, clock=clock) as one, BudgetGuard(config, clock=clock) as two:
        one.reserve("acme", "large", input_tokens=600, max_output_tokens=0)
        with pytest.raises(BudgetExceeded):
            two.reserve("acme", "large", input_tokens=600, max_output_tokens=0)


def test_all_library_errors_share_a_base() -> None:
    for error in (AllCandidatesFailed, BudgetExceeded, ConfigurationError, LedgerError, UsageError):
        assert issubclass(error, LBGError)
    assert PRICES.find("acme", "unknown") is None
