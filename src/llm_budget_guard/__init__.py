"""Embeddable budget guard for LLM API calls.

``llm-budget-guard`` sits next to the LLM client you already use. Before a call
it atomically reserves the estimated cost against a daily and a monthly budget;
afterwards it books the cost computed from the usage the provider reported. It
makes no network calls and has no dependencies.
"""

from __future__ import annotations

from llm_budget_guard.adapters import (
    Usage,
    anthropic_usage,
    auto_usage,
    explicit_usage,
    gemini_usage,
    openai_usage,
)
from llm_budget_guard.config import GuardConfig
from llm_budget_guard.errors import (
    AllCandidatesFailed,
    BudgetExceeded,
    ConfigurationError,
    LBGError,
    LedgerError,
    UsageError,
)
from llm_budget_guard.guard import (
    Attempt,
    BudgetCheck,
    BudgetGuard,
    BudgetSnapshot,
    CallResult,
)
from llm_budget_guard.ledger import CallRecord, Ledger, Reservation, UsageReport, UsageRow
from llm_budget_guard.money import MICROS, format_money, from_micros, to_micros
from llm_budget_guard.pricing import Price, PriceCatalog

__version__ = "0.1.0"

__all__ = [
    "MICROS",
    "AllCandidatesFailed",
    "Attempt",
    "BudgetCheck",
    "BudgetExceeded",
    "BudgetGuard",
    "BudgetSnapshot",
    "CallRecord",
    "CallResult",
    "ConfigurationError",
    "GuardConfig",
    "LBGError",
    "Ledger",
    "LedgerError",
    "Price",
    "PriceCatalog",
    "Reservation",
    "Usage",
    "UsageError",
    "UsageReport",
    "UsageRow",
    "__version__",
    "anthropic_usage",
    "auto_usage",
    "explicit_usage",
    "format_money",
    "from_micros",
    "gemini_usage",
    "openai_usage",
    "to_micros",
]
