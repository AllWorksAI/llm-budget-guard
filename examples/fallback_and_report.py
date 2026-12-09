"""Fall back along a model chain when a provider fails, and read the report.

Run from the repository root:

    python examples/fallback_and_report.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from llm_budget_guard import (
    AllCandidatesFailed,
    BudgetGuard,
    ConfigurationError,
    GuardConfig,
    format_money,
)


class FakeProvider:
    """A client whose first model always fails and whose second always works."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, provider: str, model: str) -> dict[str, Any]:
        self.calls.append(f"{provider}/{model}")
        if model == "gpt-4o-mini":
            raise TimeoutError("simulated provider outage")
        return {"usage": {"input_tokens": 900, "output_tokens": 250}}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = GuardConfig.example()
        config = GuardConfig(
            db_path=Path(tmp) / "ledger.db",
            prices=config.prices,
            daily_budget_micros=1_000_000,
            fallbacks={"chat": ("openai/gpt-4o-mini", "anthropic/claude-3-5-haiku-latest")},
        )
        provider = FakeProvider()

        with BudgetGuard(config) as guard:
            result = guard.call(
                task="chat",
                request=provider,
                estimate_input_tokens=1_000,
                max_output_tokens=500,
            )
            print(
                f"served by {result.provider}/{result.model} "
                f"after {len(result.attempts)} attempt(s):"
            )
            for attempt in result.attempts:
                cost = "-" if attempt.cost_micros is None else format_money(attempt.cost_micros)
                print(f"  {attempt.outcome:<20} {attempt.provider}/{attempt.model} {cost}")
            print(f"request function saw: {provider.calls}")

            report = guard.usage()
            total = report.total
            print(
                f"\nusage: {total.calls} call(s), {format_money(total.cost_micros)} total, "
                f"{total.input_tokens} input / {total.output_tokens} output tokens"
            )
            for row in report.by_model:
                print(
                    f"  {row.key}: {row.calls} call(s), {format_money(row.cost_micros)} "
                    f"({row.share:.0%} of total)"
                )

            # A model with no price is a configuration error, not a free call.
            try:
                guard.check("acme", "unpriced-model", input_tokens=10)
            except ConfigurationError as exc:
                print(f"\nunpriced model: {exc}")

            # A chain where every candidate fails surfaces the attempts.
            try:
                guard.call(
                    task="chat",
                    request=lambda p, m: (_ for _ in ()).throw(RuntimeError("down")),
                    estimate_input_tokens=1_000,
                )
            except AllCandidatesFailed as exc:
                print(f"\nall candidates failed: {len(exc.attempts)} attempt(s) recorded")


if __name__ == "__main__":
    main()
