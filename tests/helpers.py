"""Shared test utilities."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import llm_budget_guard
from llm_budget_guard import GuardConfig, Price, PriceCatalog, to_micros

PACKAGE_ROOT = Path(llm_budget_guard.__file__).resolve().parents[1]

#: One input token costs 1 micro, one output token 2, one cached token 0.5.
PRICES = PriceCatalog(
    {
        "acme/large": Price(Decimal(1), Decimal(2), Decimal("0.5")),
        "acme/small": Price(Decimal("0.1"), Decimal("0.2")),
    }
)


def us(*args: int) -> int:
    """Epoch microseconds of a UTC date-time."""
    return int(datetime(*args, tzinfo=UTC).timestamp()) * 1_000_000


class FakeClock:
    """Manually advanced clock."""

    def __init__(self, now_us: int | None = None) -> None:
        self.now_us = us(2025, 3, 10, 12) if now_us is None else now_us

    def __call__(self) -> int:
        return self.now_us

    def advance(self, *, seconds: float = 0) -> None:
        self.now_us += int(seconds * 1_000_000)


def make_config(directory: Path, **overrides: Any) -> GuardConfig:
    """Config with a 1000 micro daily budget and round test prices."""
    settings: dict[str, Any] = {
        "db_path": directory / "ledger.db",
        "daily_budget_micros": 1000,
        "default_max_output_tokens": 10,
        "prices": PRICES,
        "fallbacks": {"chat": ("acme/large", "acme/small")},
        **overrides,
    }
    return GuardConfig(**settings)


def openai_response(prompt: int, completion: int, cached: int = 0) -> dict[str, Any]:
    """Minimal OpenAI-shaped response."""
    return {
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
    }


def child_env(**extra: str) -> dict[str, str]:
    """Environment for subprocesses: this package importable, no LBG_* leftovers."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("LBG_")}
    env["PYTHONPATH"] = str(PACKAGE_ROOT)
    return {**env, **extra}


def run_cli(
    *args: str, cwd: Path, timeout: float = 60, **env: str
) -> subprocess.CompletedProcess[str]:
    """Run the CLI in a subprocess."""
    return subprocess.run(
        [sys.executable, "-m", "llm_budget_guard", *args],
        cwd=cwd,
        env=child_env(**env),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def dollars(text: str) -> int:
    """Shorthand for ``to_micros``."""
    return to_micros(text)
