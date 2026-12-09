"""The budget guard: estimate, reserve, call, settle and report.

Typical use::

    with BudgetGuard.from_toml("lbg.toml") as guard:
        result = guard.call(
            provider="openai",
            model="gpt-4o-mini",
            estimate_input_tokens=1200,
            max_output_tokens=400,
            request=lambda provider, model: client.create(model=model, max_tokens=400),
        )

The guard never performs the request itself. It only invokes the callable it is
given, and only after budget has been reserved.

Limits of the approach:

* The budget holds as long as actual cost stays within the estimate. If a call
  turns out more expensive, it already happened, so it is booked in full and may
  push the spend past the limit; the *next* call then sees the true spend. Pass
  a realistic token estimate and enforce ``max_output_tokens`` at the provider.
* A failed request is booked at zero cost. If your provider bills failed or
  timed-out requests, settle them yourself with :meth:`BudgetGuard.reserve` and
  :meth:`BudgetGuard.settle`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any

from llm_budget_guard.adapters import EXTRACTORS, Usage, check_token_count
from llm_budget_guard.config import GuardConfig, check_db_path
from llm_budget_guard.errors import (
    AllCandidatesFailed,
    BudgetExceeded,
    ConfigurationError,
    UsageError,
)
from llm_budget_guard.ledger import (
    CALL_STATUSES,
    BudgetPolicy,
    CallRecord,
    Ledger,
    Reservation,
    ReservationHook,
    UsageReport,
    WindowTotals,
)
from llm_budget_guard.pricing import Price, split_model_key
from llm_budget_guard.windows import all_time_bounds, day_bounds, month_bounds


@dataclass(frozen=True)
class BudgetCheck:
    """Outcome of a pre-flight check.

    The check reserves nothing, so a concurrent call may use the budget first;
    only :meth:`BudgetGuard.reserve` gives a guarantee.

    Attributes:
        allowed: Whether the estimate currently fits every limit.
        estimated_micros: Estimated cost of the call.
        spent_micros: Settled spend today.
        reserved_micros: Live reservations made today.
        daily_limit_micros: Daily limit, ``None`` for unlimited.
        monthly_limit_micros: Monthly limit, ``None`` for unlimited.
        day_remaining_micros: Daily limit minus spend and reservations, before
            this call. Negative after an overrun, ``None`` for unlimited.
        month_remaining_micros: The same for the month.
        reason: Human-readable explanation.
    """

    allowed: bool
    estimated_micros: int
    spent_micros: int
    reserved_micros: int
    daily_limit_micros: int | None
    monthly_limit_micros: int | None
    day_remaining_micros: int | None
    month_remaining_micros: int | None
    reason: str


@dataclass(frozen=True)
class BudgetSnapshot:
    """State of both budget windows at one instant.

    Attributes:
        currency: Currency of every amount.
        spent_micros: Settled spend today.
        reserved_micros: Live reservations made today.
        month_spent_micros: Settled spend this month.
        month_reserved_micros: Live reservations made this month.
        daily_limit_micros: Daily limit, ``None`` for unlimited.
        monthly_limit_micros: Monthly limit, ``None`` for unlimited.
        day_remaining_micros: Daily limit minus spend and reservations. Negative
            after an overrun, ``None`` for unlimited.
        month_remaining_micros: The same for the month.
        day_window: Half-open ``(start_us, end_us)`` of the current day.
        month_window: Half-open ``(start_us, end_us)`` of the current month.
    """

    currency: str
    spent_micros: int
    reserved_micros: int
    month_spent_micros: int
    month_reserved_micros: int
    daily_limit_micros: int | None
    monthly_limit_micros: int | None
    day_remaining_micros: int | None
    month_remaining_micros: int | None
    day_window: tuple[int, int]
    month_window: tuple[int, int]


@dataclass(frozen=True)
class Attempt:
    """What happened to one fallback candidate.

    Attributes:
        provider: Provider name.
        model: Model name.
        outcome: ``"ok"``, ``"blocked"`` (no budget, request not made),
            ``"failed"`` (request raised) or ``"usage_unreconciled"`` (request
            succeeded, but its usage is unknown and the estimate was booked).
        error: Denial reason when blocked, exception class name when failed,
            explanation when unreconciled.
        cost_micros: Amount booked, ``None`` when nothing was.
    """

    provider: str
    model: str
    outcome: str
    error: str | None = None
    cost_micros: int | None = None


@dataclass(frozen=True)
class CallResult:
    """Successful outcome of :meth:`BudgetGuard.call`.

    Attributes:
        value: Whatever the request callable returned.
        provider: Provider that served the call.
        model: Model that served the call.
        usage: Reported usage, ``None`` when it could not be extracted.
        cost_micros: Amount booked; the estimate when ``usage`` is ``None``.
        reservation_id: Id of the ledger record.
        attempts: One entry per candidate tried, the successful one last.
    """

    value: Any
    provider: str
    model: str
    usage: Usage | None
    cost_micros: int
    reservation_id: str
    attempts: tuple[Attempt, ...]


def _system_clock() -> int:
    """Return the current time in epoch microseconds."""
    return time.time_ns() // 1000


def _minus(limit: int | None, used: int) -> int | None:
    """Subtract from a limit that may be unlimited."""
    return None if limit is None else limit - used


class BudgetGuard:
    """Enforces daily and monthly budgets around LLM calls.

    Instances are safe to share between threads. Independent processes that use
    the same ledger file share one budget.
    """

    def __init__(self, config: GuardConfig, *, clock: Callable[[], int] | None = None) -> None:
        """Open the ledger named by ``config``.

        Args:
            config: Validated configuration.
            clock: Returns the current time in epoch microseconds; the system
                clock by default. Useful for tests.

        Raises:
            ConfigurationError: If the ledger path cannot be used.
            LedgerError: If the ledger cannot be opened.
        """
        check_db_path(config.db_path)
        self.config = config
        self._clock = clock or _system_clock
        self._ledger = Ledger(config.db_path, currency=config.currency)

    @classmethod
    def from_toml(
        cls, path: str | Path | None = None, *, clock: Callable[[], int] | None = None
    ) -> BudgetGuard:
        """Create a guard from a file and the environment; see :meth:`GuardConfig.load`."""
        return cls(GuardConfig.load(path), clock=clock)

    @property
    def ledger(self) -> Ledger:
        """The underlying ledger."""
        return self._ledger

    def close(self) -> None:
        """Close the ledger. Safe to call twice."""
        self._ledger.close()

    def __enter__(self) -> BudgetGuard:
        """Return the guard itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the guard."""
        self.close()

    # -- estimation and pre-flight ----------------------------------------

    def _price(self, provider: str, model: str) -> Price | None:
        """Return the price of a model; ``None`` means "treat as free"."""
        key = f"{provider}/{model}"
        split_model_key(key)
        found = self.config.prices.find(provider, model)
        if found is not None:
            return found[1]
        if self.config.strict_pricing:
            raise ConfigurationError(
                f'no price configured for {key!r}: add a [prices."{key}"] entry '
                "or set strict_pricing = false"
            )
        return None

    def estimate(
        self,
        provider: str,
        model: str,
        *,
        input_tokens: int,
        max_output_tokens: int | None = None,
    ) -> int:
        """Return the worst-case cost of a call in micros.

        All input is priced as non-cached and the output is assumed to reach
        ``max_output_tokens``.

        Args:
            provider: Provider name.
            model: Model name.
            input_tokens: Expected input tokens.
            max_output_tokens: Output limit of the call; the configured default
                when omitted.

        Raises:
            ConfigurationError: If the model has no price under strict pricing.
            UsageError: If a token count is invalid.
        """
        if max_output_tokens is None:
            max_output_tokens = self.config.default_max_output_tokens
        check_token_count("max_output_tokens", max_output_tokens)
        usage = Usage(input_tokens, max_output_tokens)
        price = self._price(provider, model)
        return 0 if price is None else price.cost_micros(usage)

    def _policy(self, now_us: int) -> BudgetPolicy:
        """Return the windows around ``now_us`` with the configured limits."""
        return BudgetPolicy(
            day=day_bounds(now_us, self.config.timezone),
            month=month_bounds(now_us, self.config.timezone),
            daily_limit_micros=self.config.daily_budget_micros,
            monthly_limit_micros=self.config.monthly_budget_micros,
        )

    def check(
        self,
        provider: str,
        model: str,
        *,
        input_tokens: int,
        max_output_tokens: int | None = None,
    ) -> BudgetCheck:
        """Tell whether a call would be admitted right now, without reserving.

        Takes the same arguments and raises the same errors as :meth:`estimate`.
        """
        estimated = self.estimate(
            provider, model, input_tokens=input_tokens, max_output_tokens=max_output_tokens
        )
        now_us = self._clock()
        policy = self._policy(now_us)
        totals = self._ledger.totals(policy, now_us)
        violation = policy.violation(totals, estimated)
        if violation is not None:
            reason = violation.describe(self.config.currency)
        elif self._price(provider, model) is None:
            reason = "no price configured; treated as free because strict_pricing is off"
        else:
            reason = "within budget"
        snapshot = self._snapshot(policy, totals)
        return BudgetCheck(
            allowed=violation is None,
            estimated_micros=estimated,
            spent_micros=snapshot.spent_micros,
            reserved_micros=snapshot.reserved_micros,
            daily_limit_micros=snapshot.daily_limit_micros,
            monthly_limit_micros=snapshot.monthly_limit_micros,
            day_remaining_micros=snapshot.day_remaining_micros,
            month_remaining_micros=snapshot.month_remaining_micros,
            reason=reason,
        )

    # -- reservation lifecycle --------------------------------------------

    def reserve(
        self,
        provider: str,
        model: str,
        *,
        input_tokens: int,
        max_output_tokens: int | None = None,
        task: str | None = None,
    ) -> Reservation:
        """Atomically reserve the estimated cost of a call.

        Follow up with :meth:`settle`, or use the result as a context manager.

        Raises:
            BudgetExceeded: If the estimate does not fit. Nothing is reserved.
            ConfigurationError: If the model has no price under strict pricing.
            UsageError: If a token count is invalid.
            LedgerError: If the ledger cannot be used.
        """
        estimated = self.estimate(
            provider, model, input_tokens=input_tokens, max_output_tokens=max_output_tokens
        )
        now_us = self._clock()
        reservation = self._ledger.reserve(
            provider=provider,
            model=model,
            estimated_micros=estimated,
            policy=self._policy(now_us),
            now_us=now_us,
            ttl_us=self.config.reservation_ttl_seconds * 1_000_000,
            task=task,
        )
        return replace(reservation, hook=ReservationHook(self._abandon))

    def _abandon(self, reservation: Reservation, exc: BaseException | None) -> None:
        """Clean up a reservation whose block ended without a settlement."""
        status = "unreconciled" if isinstance(exc, UsageError) else "abandoned"
        error = None if exc is None else type(exc).__name__
        self.settle(reservation, None, status=status, error=error)

    def settle(
        self,
        reservation: Reservation,
        usage: Usage | None,
        *,
        status: str = "settled",
        error: str | None = None,
        latency_ms: int | None = None,
    ) -> CallRecord:
        """Replace a reservation with the real cost of the call.

        Args:
            reservation: The reservation returned by :meth:`reserve`.
            usage: Usage reported by the provider. ``None`` with the status
                ``"failed"`` or ``"abandoned"`` books nothing; with any other
                status the cost is unknown, so the *estimate* is booked and the
                record is marked ``"unreconciled"``.
            status: ``"settled"``, ``"unreconciled"``, ``"failed"`` or
                ``"abandoned"``.
            error: Short error label to store, ideally an exception class name.
            latency_ms: Duration of the request.

        Returns:
            The stored record.

        Raises:
            LedgerError: If the reservation was already settled or the ledger
                cannot be used. The reservation then stays in place.
            UsageError: If ``usage`` is neither ``None`` nor a :class:`Usage`.
        """
        return self._settle(reservation, usage, status=status, error=error, latency_ms=latency_ms)

    def _settle(
        self,
        reservation: Reservation,
        usage: Usage | None,
        *,
        status: str,
        error: str | None = None,
        latency_ms: int | None = None,
        fallback_index: int = 0,
        tags: Mapping[str, str] | None = None,
    ) -> CallRecord:
        """Implement :meth:`settle` with the extra fields known to :meth:`call`."""
        if reservation.hook is not None:
            reservation.hook.settle_attempted = True
        if status not in CALL_STATUSES:
            raise ValueError(f"unknown call status: {status!r}")
        if usage is not None:
            if not isinstance(usage, Usage):
                raise UsageError(f"usage must be a Usage, got {type(usage).__name__}")
            price = self._price(reservation.provider, reservation.model)
            cost = 0 if price is None else price.cost_micros(usage)
        else:
            usage = Usage(0, 0)
            if status in ("failed", "abandoned"):
                cost = 0
            else:
                status = "unreconciled"
                cost = reservation.estimated_micros
        record = CallRecord(
            id=reservation.id,
            started_us=reservation.created_us,
            settled_us=self._clock(),
            provider=reservation.provider,
            model=reservation.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cost_micros=cost,
            estimated_micros=reservation.estimated_micros,
            status=status,
            task=reservation.task,
            fallback_index=fallback_index,
            latency_ms=latency_ms,
            error=error,
            tags=dict(tags or {}),
        )
        self._ledger.settle(reservation.id, record)
        return record

    @contextmanager
    def charge(
        self,
        provider: str,
        model: str,
        *,
        input_tokens: int,
        max_output_tokens: int | None = None,
        task: str | None = None,
    ) -> Iterator[Reservation]:
        """Reserve on entry and guarantee release on exit.

        Call :meth:`settle` inside the block::

            with guard.charge("openai", "gpt-4o-mini", input_tokens=900) as reservation:
                response = client.create(...)
                guard.settle(reservation, openai_usage(response))

        Takes the same arguments and raises the same errors as :meth:`reserve`.
        See :class:`Reservation` for what happens without a settlement.
        """
        with self.reserve(
            provider,
            model,
            input_tokens=input_tokens,
            max_output_tokens=max_output_tokens,
            task=task,
        ) as reservation:
            yield reservation

    # -- one-call API -----------------------------------------------------

    def _candidates(
        self, task: str | None, provider: str | None, model: str | None
    ) -> list[tuple[str, str]]:
        """Resolve the arguments of :meth:`call` to an ordered candidate list."""
        if task is not None and task in self.config.fallbacks:
            return [split_model_key(entry) for entry in self.config.fallbacks[task]]
        if provider is not None and model is not None:
            return [(provider, model)]
        if provider is not None or model is not None:
            raise ConfigurationError("provider and model must be given together")
        if task is None:
            raise ConfigurationError("call() needs a task or a provider and model")
        known = ", ".join(sorted(self.config.fallbacks)) or "none"
        raise ConfigurationError(f"no fallback chain for task {task!r} (configured: {known})")

    def call(
        self,
        *,
        task: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        request: Callable[[str, str], Any],
        estimate_input_tokens: int | Callable[[str, str], int],
        max_output_tokens: int | None = None,
        extract: Callable[[Any], Usage] | str = "auto",
        tags: Mapping[str, str] | None = None,
    ) -> CallResult:
        """Make one guarded call, falling back along the task's chain.

        Candidates are tried in order. A candidate without budget is skipped, one
        whose request raises is released and skipped, and the first success is
        settled and returned. When usage cannot be extracted from a successful
        response, the estimate is booked and the result is still returned.

        Args:
            task: Names a chain in ``config.fallbacks`` and labels the record. If
                such a chain exists it takes precedence over ``provider`` and
                ``model``; otherwise the task is only a label.
            provider: Provider to call when no chain applies.
            model: Model to call when no chain applies.
            request: Performs the call, given provider and model.
            estimate_input_tokens: Expected input tokens, or a function of
                provider and model returning them.
            max_output_tokens: Output limit used for the estimate. Pass the same
                limit to the provider.
            extract: ``"auto"``, ``"openai"``, ``"anthropic"``, ``"gemini"``, or a
                function from response to :class:`Usage`.
            tags: String labels stored in plain text with the record.

        Returns:
            The response with its cost and the attempts made.

        Raises:
            BudgetExceeded: If every candidate was blocked. No request was made.
            AllCandidatesFailed: If no candidate succeeded and at least one
                request raised; the last such exception is the cause.
            ConfigurationError: If the task, model price or extractor is unknown.
            UsageError: If the estimated token count is invalid.
            LedgerError: If the ledger cannot be used. When this happens while
                settling, the request was made and its reservation stays in
                place until it expires.
        """
        if isinstance(extract, str):
            if extract not in EXTRACTORS:
                known = ", ".join(sorted(EXTRACTORS))
                raise ConfigurationError(f"unknown extractor {extract!r} (expected: {known})")
            extract = EXTRACTORS[extract]
        for key, value in (tags or {}).items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("tags must map strings to strings")

        attempts: list[Attempt] = []
        denials: list[BudgetExceeded] = []
        last_error: Exception | None = None
        for index, (name, variant) in enumerate(self._candidates(task, provider, model)):
            tokens = (
                estimate_input_tokens(name, variant)
                if callable(estimate_input_tokens)
                else estimate_input_tokens
            )
            try:
                reservation = self.reserve(
                    name,
                    variant,
                    input_tokens=tokens,
                    max_output_tokens=max_output_tokens,
                    task=task,
                )
            except BudgetExceeded as exc:
                denials.append(exc)
                attempts.append(Attempt(name, variant, "blocked", str(exc)))
                continue

            started_us = self._clock()
            try:
                value = request(name, variant)
            except BaseException as exc:
                self._settle(
                    reservation,
                    None,
                    status="failed",
                    error=type(exc).__name__,
                    latency_ms=self._elapsed_ms(started_us),
                    fallback_index=index,
                    tags=tags,
                )
                if not isinstance(exc, Exception):
                    raise
                last_error = exc
                attempts.append(Attempt(name, variant, "failed", type(exc).__name__))
                continue
            latency_ms = self._elapsed_ms(started_us)

            usage: Usage | None = None
            problem: str | None = None
            try:
                usage = extract(value)
                if not isinstance(usage, Usage):
                    raise UsageError(f"extractor returned {type(usage).__name__}, not Usage")
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    self._settle(
                        reservation,
                        None,
                        status="unreconciled",
                        error=type(exc).__name__,
                        latency_ms=latency_ms,
                        fallback_index=index,
                        tags=tags,
                    )
                    raise
                # The call happened and may have cost money: whatever is wrong
                # with the extraction, book the estimate and keep the response.
                usage = None
                problem = type(exc).__name__
                detail = str(exc) if isinstance(exc, UsageError) else problem
            record = self._settle(
                reservation,
                usage,
                status="settled",
                error=problem,
                latency_ms=latency_ms,
                fallback_index=index,
                tags=tags,
            )
            if usage is None:
                attempt = Attempt(
                    name,
                    variant,
                    "usage_unreconciled",
                    f"usage unknown, booked the estimate: {detail}",
                    record.cost_micros,
                )
            else:
                attempt = Attempt(name, variant, "ok", None, record.cost_micros)
            return CallResult(
                value=value,
                provider=name,
                model=variant,
                usage=usage,
                cost_micros=record.cost_micros,
                reservation_id=record.id,
                attempts=(*attempts, attempt),
            )

        if last_error is not None:
            summary = ", ".join(f"{a.provider}/{a.model} {a.outcome}" for a in attempts)
            raise AllCandidatesFailed(
                f"no candidate succeeded: {summary}", attempts=tuple(attempts)
            ) from last_error
        last = denials[-1]
        prefix = f"all {len(denials)} candidates blocked; last: " if len(denials) > 1 else ""
        raise BudgetExceeded(
            f"{prefix}{last}",
            provider=last.provider,
            model=last.model,
            estimated_micros=last.estimated_micros,
            scope=last.scope,
            spent_micros=last.spent_micros,
            reserved_micros=last.reserved_micros,
            limit_micros=last.limit_micros,
            attempts=tuple(attempts),
            denials=tuple(denials),
        ) from last

    def _elapsed_ms(self, started_us: int) -> int:
        """Return milliseconds since ``started_us``, never negative."""
        return max(0, (self._clock() - started_us) // 1000)

    # -- reporting --------------------------------------------------------

    def _snapshot(self, policy: BudgetPolicy, totals: WindowTotals) -> BudgetSnapshot:
        """Combine limits and totals read at one instant."""
        return BudgetSnapshot(
            currency=self.config.currency,
            spent_micros=totals.day_spent_micros,
            reserved_micros=totals.day_reserved_micros,
            month_spent_micros=totals.month_spent_micros,
            month_reserved_micros=totals.month_reserved_micros,
            daily_limit_micros=policy.daily_limit_micros,
            monthly_limit_micros=policy.monthly_limit_micros,
            day_remaining_micros=_minus(
                policy.daily_limit_micros, totals.day_spent_micros + totals.day_reserved_micros
            ),
            month_remaining_micros=_minus(
                policy.monthly_limit_micros,
                totals.month_spent_micros + totals.month_reserved_micros,
            ),
            day_window=policy.day,
            month_window=policy.month,
        )

    def remaining(self) -> BudgetSnapshot:
        """Return spend, reservations and remaining budget right now."""
        now_us = self._clock()
        policy = self._policy(now_us)
        return self._snapshot(policy, self._ledger.totals(policy, now_us))

    def usage(
        self,
        *,
        since_us: int | None = None,
        until_us: int | None = None,
        task: str | None = None,
    ) -> UsageReport:
        """Aggregate calls by model and by task.

        Args:
            since_us: Inclusive start in epoch microseconds; unbounded by default.
            until_us: Exclusive end in epoch microseconds; unbounded by default.
            task: Only include calls with this task label.
        """
        first, last = all_time_bounds()
        return self._ledger.usage(
            since_us=first if since_us is None else since_us,
            until_us=last if until_us is None else until_us,
            task=task,
        )

    def records(
        self,
        *,
        since_us: int | None = None,
        until_us: int | None = None,
        task: str | None = None,
        limit: int = 100,
    ) -> list[CallRecord]:
        """Return individual calls, most recent first.

        Takes the same filters as :meth:`usage`, plus the maximum number of
        records to return.
        """
        first, last = all_time_bounds()
        return self._ledger.records(
            since_us=first if since_us is None else since_us,
            until_us=last if until_us is None else until_us,
            task=task,
            limit=limit,
        )
