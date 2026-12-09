"""Offline demonstration with a mock provider.

``lbg demo`` runs guarded calls on several threads against a temporary ledger.
Nothing leaves the process and the user's own ledger is never opened.

The output depends only on the arguments. Since the point in time at which a
budget runs out would normally depend on thread scheduling, the demo proceeds in
waves of one call per worker: calls of a wave reserve budget in order, are then
all in flight together, and finish in order. The guard itself needs no such
coordination; the waves only make the printed numbers reproducible.
"""

from __future__ import annotations

import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from llm_budget_guard.adapters import Usage
from llm_budget_guard.config import GuardConfig
from llm_budget_guard.errors import BudgetExceeded
from llm_budget_guard.guard import BudgetGuard, CallResult
from llm_budget_guard.money import format_money
from llm_budget_guard.pricing import Price, PriceCatalog

PRIMARY = "mock/primary-large"
BACKUP = "mock/backup-small"

# Illustrative demo rates, not the prices of any real model.
_PRIMARY_PRICE = Price(Decimal("3.00"), Decimal("15.00"), source="illustrative demo rates")
_BACKUP_PRICE = Price(Decimal("0.80"), Decimal("4.00"), source="illustrative demo rates")

_NOW_US = 1_738_411_200_000_000  # fixed demo clock: 2025-02-01 12:00 UTC
_MAX_OUTPUT_TOKENS = 400
_TYPICAL_INPUT_TOKENS = 250
_FAIL_EVERY = 7
_FAIL_OFFSET = 3
_WORDS = ("budget", "ledger", "window", "token", "reserve", "settle", "model", "answer")


class MockProviderError(RuntimeError):
    """Simulated outage of the primary model."""


def count_tokens(text: str) -> int:
    """Approximate a token count as a quarter of the character count."""
    return len(text) // 4


@dataclass(frozen=True)
class MockProvider:
    """Deterministic stand-in for an LLM API.

    Attributes:
        seed: Seed for response lengths.
        latency_s: Simulated latency of each request in seconds.
    """

    seed: int
    latency_s: float = 0.003

    def complete(self, index: int, name: str, prompt: str) -> dict[str, Any]:
        """Answer call number ``index`` as the model ``name`` (``"provider/model"``).

        The two models use the response shapes of two different real APIs. Every
        seventh call to the primary model fails, starting with the third.
        """
        time.sleep(self.latency_s)
        output_tokens = self._output_tokens(index, name)
        if name == PRIMARY:
            if index % _FAIL_EVERY == _FAIL_OFFSET:
                raise MockProviderError("simulated outage")
            return {
                "usage": {
                    "prompt_tokens": count_tokens(prompt),
                    "completion_tokens": output_tokens,
                }
            }
        return {
            "usage": {
                "input_tokens": count_tokens(prompt),
                "output_tokens": output_tokens,
            }
        }

    def _output_tokens(self, index: int, name: str) -> int:
        """Draw a response length below the limit, independent of call order."""
        rng = random.Random(f"{self.seed}:{index}:{name}")
        return rng.randint(_MAX_OUTPUT_TOKENS // 2, _MAX_OUTPUT_TOKENS)


class _Turns:
    """Lets threads proceed strictly in index order."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._next = 1

    def wait(self, index: int) -> None:
        """Block until every turn below ``index`` is finished."""
        with self._condition:
            self._condition.wait_for(lambda: self._next >= index)

    def finish(self, index: int) -> None:
        """Mark turn ``index`` as finished; repeated calls have no effect."""
        with self._condition:
            if self._next == index:
                self._next += 1
                self._condition.notify_all()


@dataclass
class _Runner:
    """Runs numbered calls against one guard."""

    guard: BudgetGuard
    provider: MockProvider
    prompts: list[str]
    admission: _Turns = field(default_factory=_Turns)
    completion: _Turns = field(default_factory=_Turns)

    def run(self, index: int, wave_end: int) -> CallResult | BudgetExceeded:
        """Run call ``index`` (1-based) of the wave that ends at ``wave_end``."""
        prompt = self.prompts[index - 1]

        def request(provider: str, model: str) -> dict[str, Any]:
            # Reached only with budget reserved: let the next call reserve, and
            # stay in flight until the whole wave has been admitted.
            self.admission.finish(index)
            self.admission.wait(wave_end + 1)
            try:
                return self.provider.complete(index, f"{provider}/{model}", prompt)
            finally:
                self.completion.wait(index)

        self.admission.wait(index)
        try:
            return self.guard.call(
                task="demo",
                request=request,
                estimate_input_tokens=count_tokens(prompt),
                max_output_tokens=_MAX_OUTPUT_TOKENS,
            )
        except BudgetExceeded as exc:
            return exc
        finally:
            self.admission.finish(index)
            self.completion.wait(index)
            self.completion.finish(index)


def _prompts(calls: int, seed: int) -> list[str]:
    """Generate reproducible prompts of varying length."""
    rng = random.Random(seed)
    return [" ".join(rng.choices(_WORDS, k=rng.randint(60, 240))) for _ in range(calls)]


def run_demo(
    *,
    calls: int = 20,
    workers: int = 4,
    budget_micros: int | None = None,
    seed: int = 7,
    latency_s: float = 0.003,
) -> dict[str, Any]:
    """Run the demo and return its report as JSON-serialisable data.

    Args:
        calls: Number of calls to attempt.
        workers: Number of threads.
        budget_micros: Daily budget. By default about half of what the calls are
            estimated to cost, so that it runs out along the way.
        seed: Seed for prompts and response lengths.
        latency_s: Simulated latency per request in seconds.

    Returns:
        The report printed by ``lbg demo``.
    """
    if calls < 1 or workers < 1:
        raise ValueError("calls and workers must be at least 1")
    prompts = _prompts(calls, seed)
    if budget_micros is None:
        typical = Usage(_TYPICAL_INPUT_TOKENS, _MAX_OUTPUT_TOKENS)
        budget_micros = _PRIMARY_PRICE.cost_micros(typical) * calls // 2

    with tempfile.TemporaryDirectory(prefix="lbg-demo-") as directory:
        config = replace(
            GuardConfig.example(),
            db_path=Path(directory) / "ledger.db",
            daily_budget_micros=budget_micros,
            monthly_budget_micros=None,
            prices=PriceCatalog({PRIMARY: _PRIMARY_PRICE, BACKUP: _BACKUP_PRICE}),
            fallbacks={"demo": (PRIMARY, BACKUP)},
        )
        with BudgetGuard(config, clock=lambda: _NOW_US) as guard:
            runner = _Runner(guard, MockProvider(seed, latency_s), prompts)
            outcomes: list[CallResult | BudgetExceeded] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(1, calls + 1, workers):
                    end = min(start + workers - 1, calls)
                    wave = range(start, end + 1)
                    outcomes.extend(pool.map(runner.run, wave, [end] * len(wave)))
            snapshot = guard.remaining()
            usage = guard.usage()
            records = guard.records(limit=2 * calls)

    results = [outcome for outcome in outcomes if isinstance(outcome, CallResult)]
    completed = [record for record in records if record.status == "settled"]
    first_attempts = [result.attempts[0].outcome for result in results if len(result.attempts) > 1]
    estimated = sum(record.estimated_micros for record in completed)
    actual = sum(record.cost_micros for record in completed)
    return {
        "note": "offline demo: mock provider, illustrative demo rates",
        "seed": seed,
        "workers": workers,
        "currency": snapshot.currency,
        "calls": calls,
        "succeeded": len(results),
        "blocked": len(outcomes) - len(results),
        "fallbacks": len(first_attempts),
        "fallbacks_after_failure": first_attempts.count("failed"),
        "fallbacks_after_denial": first_attempts.count("blocked"),
        "budget_micros": budget_micros,
        "spent_micros": snapshot.spent_micros,
        "reserved_micros": snapshot.reserved_micros,
        "remaining_micros": snapshot.day_remaining_micros,
        "estimated_micros": estimated,
        "actual_micros": actual,
        "released_micros": estimated - actual,
        "within_budget": snapshot.spent_micros <= budget_micros,
        "models": [
            {
                "model": row.key,
                "calls": row.calls,
                "failed_calls": row.failed_calls,
                "input_tokens": row.input_tokens,
                "output_tokens": row.output_tokens,
                "cost_micros": row.cost_micros,
            }
            for row in usage.by_model
        ],
    }


def explain(report: dict[str, Any]) -> str:
    """Summarise a demo report in one sentence."""
    currency = report["currency"]
    spent = format_money(report["spent_micros"], currency)
    budget = format_money(report["budget_micros"], currency)
    text = (
        f"{report['succeeded']} of {report['calls']} calls ran, {report['fallbacks']} of them on"
        f" the backup model; blocked before any request was made: {report['blocked']};"
    )
    return f"{text} spend stopped at {spent} of {budget}."
