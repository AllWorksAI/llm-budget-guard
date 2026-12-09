"""Guard one call with the client you already use.

Run from the repository root:

    python examples/quickstart.py

No API key and no network access: the "provider" below is a small local
function that returns the same response shape an OpenAI-compatible API returns.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from llm_budget_guard import (
    BudgetExceeded,
    BudgetGuard,
    BudgetSnapshot,
    GuardConfig,
    auto_usage,
    format_money,
)


def describe(snapshot: BudgetSnapshot) -> str:
    """Render the two budget windows of a snapshot on one line."""
    parts = []
    for label, spent, reserved, limit, remaining in (
        (
            "day",
            snapshot.spent_micros,
            snapshot.reserved_micros,
            snapshot.daily_limit_micros,
            snapshot.day_remaining_micros,
        ),
        (
            "month",
            snapshot.month_spent_micros,
            snapshot.month_reserved_micros,
            snapshot.monthly_limit_micros,
            snapshot.month_remaining_micros,
        ),
    ):
        text = f"{label}: spent {format_money(spent)}"
        if reserved:
            text += f" + reserved {format_money(reserved)}"
        text += f" of {format_money(limit)}" if limit is not None else " (unlimited)"
        if remaining is not None:
            text += f", remaining {format_money(max(remaining, 0))}"
        parts.append(text)
    return " | ".join(parts)


def fake_chat_completion(prompt: str) -> dict[str, Any]:
    """Stand-in for ``client.chat.completions.create(...)``."""
    return {
        "choices": [{"message": {"content": f"echo: {prompt}"}}],
        "usage": {"prompt_tokens": 640, "completion_tokens": 120},
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = GuardConfig.example()
        config = GuardConfig(
            db_path=Path(tmp) / "ledger.db",
            prices=config.prices,
            daily_budget_micros=250_000,  # $0.25 for the day
            monthly_budget_micros=5_000_000,
        )

        with BudgetGuard(config) as guard:
            print("before:", describe(guard.remaining()))

            # 1. Reserve the worst case before the request leaves the process.
            with guard.charge(
                "openai", "gpt-4o-mini", input_tokens=800, max_output_tokens=400
            ) as held:
                try:
                    response = fake_chat_completion("summarise this thread")
                except Exception as exc:  # your client's failure, not the guard's
                    guard.settle(held, None, status="failed", error=type(exc).__name__)
                    raise
                # 2. Book the real cost from the usage the provider reported.
                record = guard.settle(held, auto_usage(response))

            print(f"call  : {record.provider}/{record.model}")
            print(f"usage : {record.input_tokens} in / {record.output_tokens} out")
            print(
                f"cost  : {format_money(record.cost_micros)} (estimated "
                f"{format_money(record.estimated_micros)})"
            )
            print("after :", describe(guard.remaining()))

            # 3. A call that cannot fit the remaining budget is refused before
            #    the request function is ever invoked.
            try:
                with guard.charge(
                    "openai", "gpt-4o", input_tokens=200_000, max_output_tokens=2_000
                ):
                    raise AssertionError("unreachable: the reservation should have been refused")
            except BudgetExceeded as exc:
                print("refused:", exc)


if __name__ == "__main__":
    main()
