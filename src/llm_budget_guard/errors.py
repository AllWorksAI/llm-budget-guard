"""Exception hierarchy for llm-budget-guard.

All errors raised by this library derive from :class:`LBGError` so callers
can catch everything with a single ``except`` clause.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_budget_guard.guard import Attempt


class LBGError(Exception):
    """Base class for all llm-budget-guard errors."""


class ConfigurationError(LBGError):
    """Raised when configuration, catalogue data or environment input is invalid."""


class UsageError(LBGError):
    """Raised when provider usage cannot be extracted from a response or is malformed."""


class LedgerError(LBGError):
    """Raised when the SQLite ledger cannot be used.

    Examples: the ledger path is a directory, the file is not a database,
    the schema is newer than this library understands, the database stayed
    locked for longer than the busy timeout, or a reservation was already
    settled.
    """


class BudgetExceeded(LBGError):
    """Raised when a reservation would overshoot the daily or monthly budget.

    Carries the numbers behind the decision so callers can report them
    without another ledger round-trip. ``attempts`` and ``denials`` are
    populated by :meth:`BudgetGuard.call` when every fallback candidate was
    blocked; the scalar attributes then describe the last candidate.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        model: str = "",
        estimated_micros: int = 0,
        scope: str = "daily",
        spent_micros: int = 0,
        reserved_micros: int = 0,
        limit_micros: int | None = None,
        attempts: tuple[Attempt, ...] = (),
        denials: tuple[BudgetExceeded, ...] = (),
    ) -> None:
        """Store the denial snapshot alongside the exception message.

        Args:
            message: Human-readable reason, naming the violated scope.
            provider: Provider of the denied candidate (``""`` if unknown).
            model: Model of the denied candidate (``""`` if unknown).
            estimated_micros: Cost estimate that did not fit, in micro-units.
            scope: Which window was violated (``"daily"`` or ``"monthly"``).
            spent_micros: Settled spend in the violated window.
            reserved_micros: Live reservations in the violated window.
            limit_micros: The violated limit, or ``None`` when unlimited.
            attempts: Per-candidate attempts, set by ``BudgetGuard.call``.
            denials: Per-candidate denial snapshots, set by ``BudgetGuard.call``.
        """
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.estimated_micros = estimated_micros
        self.scope = scope
        self.spent_micros = spent_micros
        self.reserved_micros = reserved_micros
        self.limit_micros = limit_micros
        self.attempts = attempts
        self.denials = denials


class AllCandidatesFailed(LBGError):
    """Raised when no candidate succeeded and at least one request failed.

    ``attempts`` records one entry per candidate, including candidates that
    were blocked by the budget. The ``__cause__`` of the raised instance is
    the last exception raised by a request.
    """

    def __init__(self, message: str, *, attempts: tuple[Attempt, ...] = ()) -> None:
        """Store the per-candidate attempts alongside the message."""
        super().__init__(message)
        self.attempts = attempts
