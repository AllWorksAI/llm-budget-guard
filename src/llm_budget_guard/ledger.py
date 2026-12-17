"""SQLite ledger: live reservations and settled calls.

This module is where the budget is actually enforced. The rules it upholds:

* **Reserving is atomic.** :meth:`Ledger.reserve` sums the spend and inserts the
  reservation inside one ``BEGIN IMMEDIATE`` transaction. SQLite admits a single
  writer per database file, so no other thread or process can act between the
  check and the insert, and concurrent callers cannot jointly overshoot a limit.
* **Settling is atomic.** :meth:`Ledger.settle` deletes the reservation and
  inserts the call in one transaction, so a crash leaves exactly one of the two
  and nothing is counted twice or lost.
* **A call belongs to the window in which it was reserved.** A call reserved at
  23:59 and settled at 00:01 counts against the day that admitted it, before and
  after settlement.

Connections are opened in autocommit mode (``isolation_level=None``) with
explicit transactions, and are never shared: each thread lazily gets its own,
and a forked child opens new ones.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from llm_budget_guard.errors import BudgetExceeded, LedgerError
from llm_budget_guard.money import format_money

#: Version of the on-disk schema written by this release.
SCHEMA_VERSION: int = 1

#: Every status a stored call can have.
CALL_STATUSES: frozenset[str] = frozenset({"settled", "unreconciled", "failed", "abandoned"})

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS calls (
        id TEXT PRIMARY KEY,
        started_us INTEGER NOT NULL,
        settled_us INTEGER NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        input_tokens INTEGER NOT NULL,
        output_tokens INTEGER NOT NULL,
        cached_input_tokens INTEGER NOT NULL,
        cost_micros INTEGER NOT NULL CHECK (cost_micros >= 0),
        estimated_micros INTEGER NOT NULL CHECK (estimated_micros >= 0),
        status TEXT NOT NULL,
        task TEXT,
        fallback_index INTEGER NOT NULL,
        latency_ms INTEGER,
        error TEXT,
        tags TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS reservations (
        id TEXT PRIMARY KEY,
        created_us INTEGER NOT NULL,
        expires_us INTEGER NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        estimated_micros INTEGER NOT NULL CHECK (estimated_micros >= 0),
        task TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS idx_calls_started ON calls (started_us, cost_micros)",
    "CREATE INDEX IF NOT EXISTS idx_reservations_created ON reservations (created_us)",
    "CREATE INDEX IF NOT EXISTS idx_reservations_expires ON reservations (expires_us)",
)

_CALL_COLUMNS = (
    "id, started_us, settled_us, provider, model, input_tokens, output_tokens, "
    "cached_input_tokens, cost_micros, estimated_micros, status, task, fallback_index, "
    "latency_ms, error, tags"
)


class ReservationHook:
    """Links a reservation to the guard that must clean it up.

    ``settle_attempted`` is set as soon as a settlement is attempted, so leaving
    a ``with`` block never overwrites the outcome of an explicit ``settle``.
    """

    __slots__ = ("abandon", "settle_attempted")

    def __init__(self, abandon: Callable[[Reservation, BaseException | None], None]) -> None:
        """Store the callback that releases an unsettled reservation."""
        self.abandon = abandon
        self.settle_attempted = False


@dataclass(frozen=True)
class Reservation:
    """Budget set aside for one in-flight call.

    A Reservation is process-local and not picklable: a ledger *file* may be
    shared between processes, but a Reservation object must not be passed
    across a process boundary.

    Use it as a context manager to guarantee cleanup: leaving the block without
    an explicit :meth:`BudgetGuard.settle` books the call as ``"abandoned"`` at
    no cost and releases the reservation. The exception is a block left by a
    :class:`UsageError`: the provider was called but its usage is unknown, so
    the estimate is booked as ``"unreconciled"``.

    Attributes:
        id: Unique id, reused as the id of the settled call.
        provider: Provider name.
        model: Model name.
        estimated_micros: Amount set aside.
        created_us: Creation time; decides which day and month it counts in.
        expires_us: When the reservation stops counting if never settled.
        task: Optional task label.
    """

    id: str
    provider: str
    model: str
    estimated_micros: int
    created_us: int
    expires_us: int
    task: str | None = None
    hook: ReservationHook | None = field(default=None, repr=False, compare=False)

    def __enter__(self) -> Reservation:
        """Return the reservation itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the reservation unless a settlement was attempted."""
        if self.hook is None or self.hook.settle_attempted:
            return
        try:
            self.hook.abandon(self, exc)
        except LedgerError:
            # Do not mask the caller's exception; the reservation will expire.
            if exc is None:
                raise


@dataclass(frozen=True)
class CallRecord:
    """One call as stored in the ledger.

    Attributes:
        id: Id of the reservation that admitted the call.
        started_us: When the call was reserved; decides its budget window.
        settled_us: When the call was settled.
        provider: Provider name.
        model: Model name.
        input_tokens: Non-cached input tokens (zero when usage is unknown).
        output_tokens: Output tokens (zero when usage is unknown).
        cached_input_tokens: Cached input tokens.
        cost_micros: Amount booked against the budget.
        estimated_micros: Amount that had been reserved.
        status: ``"settled"``, ``"unreconciled"`` (cost is the estimate),
            ``"failed"`` or ``"abandoned"``.
        task: Optional task label.
        fallback_index: Position in the fallback chain, ``0`` for the first.
        latency_ms: Duration of the request, when measured.
        error: Exception class name for failed calls.
        tags: Caller-supplied labels.
    """

    id: str
    started_us: int
    settled_us: int
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_micros: int
    estimated_micros: int
    status: str
    task: str | None = None
    fallback_index: int = 0
    latency_ms: int | None = None
    error: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class WindowTotals:
    """Settled spend and live reservations in the current day and month."""

    day_spent_micros: int
    day_reserved_micros: int
    month_spent_micros: int
    month_reserved_micros: int


@dataclass(frozen=True)
class BudgetPolicy:
    """Window bounds and limits a reservation is checked against.

    Attributes:
        day: Half-open ``(start_us, end_us)`` of the current day.
        month: Half-open ``(start_us, end_us)`` of the current month.
        daily_limit_micros: Daily limit, ``None`` for unlimited.
        monthly_limit_micros: Monthly limit, ``None`` for unlimited.
    """

    day: tuple[int, int]
    month: tuple[int, int]
    daily_limit_micros: int | None = None
    monthly_limit_micros: int | None = None

    def violation(self, totals: WindowTotals, estimated_micros: int) -> Violation | None:
        """Return the first limit that ``estimated_micros`` would break, if any."""
        for scope, limit, spent, reserved in (
            (
                "daily",
                self.daily_limit_micros,
                totals.day_spent_micros,
                totals.day_reserved_micros,
            ),
            (
                "monthly",
                self.monthly_limit_micros,
                totals.month_spent_micros,
                totals.month_reserved_micros,
            ),
        ):
            if limit is not None and spent + reserved + estimated_micros > limit:
                return Violation(scope, limit, spent, reserved, estimated_micros)
        return None


@dataclass(frozen=True)
class Violation:
    """The numbers behind a budget denial."""

    scope: str
    limit_micros: int
    spent_micros: int
    reserved_micros: int
    estimated_micros: int

    def describe(self, currency: str) -> str:
        """Return a one-line explanation with formatted amounts."""
        return (
            f"{self.scope} budget exceeded: spent {format_money(self.spent_micros, currency)}"
            f" + reserved {format_money(self.reserved_micros, currency)}"
            f" + estimate {format_money(self.estimated_micros, currency)}"
            f" > limit {format_money(self.limit_micros, currency)}"
        )


@dataclass(frozen=True)
class UsageRow:
    """Aggregated usage of one group of calls.

    Attributes:
        key: ``"provider/model"`` or the task label; ``None`` for calls without
            a task and for the grand total.
        calls: Calls that were completed (settled or unreconciled).
        unreconciled_calls: Subset of ``calls`` booked at their estimate.
        failed_calls: Calls that failed or were abandoned.
        input_tokens: Non-cached input tokens.
        output_tokens: Output tokens.
        cached_input_tokens: Cached input tokens.
        cost_micros: Total cost.
        share: Fraction of the total cost, between 0 and 1.
    """

    key: str | None
    calls: int
    unreconciled_calls: int
    failed_calls: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_micros: int
    share: float


@dataclass(frozen=True)
class UsageReport:
    """Aggregated usage over a half-open time range ``[since_us, until_us)``."""

    since_us: int
    until_us: int
    total: UsageRow
    by_model: tuple[UsageRow, ...]
    by_task: tuple[UsageRow, ...]


# Connections inherited through fork() must be neither used nor closed by the
# child (SQLite forbids both), so they are kept alive here instead.
_FORKED_CONNECTIONS: list[sqlite3.Connection] = []


class _ThreadConnection:
    """A connection owned by one thread, closed when that thread goes away."""

    def __init__(self, raw: sqlite3.Connection) -> None:
        self.raw = raw
        self.pid = os.getpid()
        self.closed = False
        # Held during each operation so Ledger.close() cannot interrupt one.
        self.lock = threading.Lock()

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.pid == os.getpid():
                self.raw.close()
            else:
                _FORKED_CONNECTIONS.append(self.raw)

    def __del__(self) -> None:
        self.close()


def _is_busy(exc: sqlite3.Error) -> bool:
    """Tell whether an error means "locked by someone else"."""
    code = getattr(exc, "sqlite_errorcode", None)
    return code is not None and (code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


class Ledger:
    """Durable, concurrency-safe store of reservations and calls.

    One instance may be used from any number of threads, and any number of
    processes may open the same file. The file must live on a local filesystem:
    SQLite locking is unreliable on many network filesystems.
    """

    def __init__(
        self, path: str | Path, *, busy_timeout_ms: int = 5000, currency: str = "USD"
    ) -> None:
        """Open the ledger, creating the file and its directory when missing.

        Args:
            path: Database file. ``":memory:"`` is rejected because an in-memory
                database cannot be shared between connections.
            busy_timeout_ms: How long to wait for another writer.
            currency: Currency used to format amounts in error messages.

        Raises:
            LedgerError: If the file cannot be opened, is not a database, or was
                written by a newer release.
        """
        if str(path) in ("", ":memory:"):
            raise LedgerError("the ledger needs a file path; in-memory databases are not supported")
        if type(busy_timeout_ms) is not int or busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be a non-negative integer")
        self.path = Path(path).expanduser()
        self._busy_timeout_ms = busy_timeout_ms
        self._currency = currency
        self._local = threading.local()
        self._connections: weakref.WeakSet[_ThreadConnection] = weakref.WeakSet()
        self._lock = threading.Lock()
        self._closed = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise LedgerError(
                f"cannot create ledger directory {self.path.parent}: {exc.strerror}"
            ) from exc
        is_new = not self.path.exists()
        try:
            self._create_schema()
        except LedgerError:
            self.close()
            raise
        if is_new and os.name != "nt":
            with suppress(OSError):
                os.chmod(self.path, 0o600)

    # -- connections and transactions -------------------------------------

    def _error(self, exc: sqlite3.Error) -> LedgerError:
        """Translate a SQLite error into a ``LedgerError`` naming the file."""
        if _is_busy(exc):
            return LedgerError(
                f"ledger {self.path} is locked: no access within {self._busy_timeout_ms} ms"
            )
        return LedgerError(f"ledger {self.path} is not usable: {exc}")

    def _open(self) -> sqlite3.Connection:
        """Open and configure a new connection."""
        # check_same_thread is off only so close() can close other threads'
        # connections; statements always run on the owning thread.
        raw = sqlite3.connect(
            self.path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            raw.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}")
            # Switching a new file to WAL can report "locked" without consulting
            # the busy handler when several processes open it at once.
            deadline = time.monotonic() + self._busy_timeout_ms / 1000
            while True:
                try:
                    raw.execute("PRAGMA journal_mode = WAL").fetchone()
                    break
                except sqlite3.OperationalError as exc:
                    if not _is_busy(exc) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.005)
            raw.execute("PRAGMA synchronous = NORMAL")
        except BaseException:
            raw.close()
            raise
        return raw

    def _connection(self) -> _ThreadConnection:
        """Return the calling thread's connection, opening it on first use."""
        current: _ThreadConnection | None = getattr(self._local, "connection", None)
        if current is not None and current.pid == os.getpid() and not current.closed:
            return current
        # Opening under the lock means close() either sees this connection or
        # has already marked the ledger as closed.
        with self._lock:
            if self._closed:
                raise LedgerError(f"ledger {self.path} is closed")
            fresh = _ThreadConnection(self._open())
            self._connections.add(fresh)
        self._local.connection = fresh
        return fresh

    @contextmanager
    def _transaction(self, mode: Literal["IMMEDIATE", "DEFERRED"]) -> Iterator[sqlite3.Connection]:
        """Run a block in one transaction: commit on success, else roll back.

        Writers must use ``IMMEDIATE``, which takes the write lock *before* the
        first read. ``DEFERRED`` gives readers a consistent snapshot.
        """
        try:
            connection = self._connection()
            with connection.lock:
                if connection.closed:
                    raise LedgerError(f"ledger {self.path} is closed")
                raw = connection.raw
                try:
                    raw.execute(f"BEGIN {mode}")
                    yield raw
                    raw.execute("COMMIT")
                except BaseException:
                    if raw.in_transaction:
                        raw.execute("ROLLBACK")
                    raise
        except sqlite3.Error as exc:
            raise self._error(exc) from exc

    def _create_schema(self) -> None:
        """Create missing tables and check the schema version."""
        with self._transaction("IMMEDIATE") as db:
            has_meta = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
            ).fetchone()
            if has_meta:
                row = db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
                found = None if row is None else str(row[0])
                if found == str(SCHEMA_VERSION):
                    return
                if found is not None and found.isdecimal() and int(found) > SCHEMA_VERSION:
                    raise LedgerError(
                        f"ledger {self.path} uses schema version {found}, but this release "
                        f"supports version {SCHEMA_VERSION}; upgrade llm-budget-guard"
                    )
                raise LedgerError(
                    f"ledger {self.path} has an unrecognised schema version: {found!r}"
                )
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def close(self) -> None:
        """Close every connection; later operations raise ``LedgerError``.

        Waits for operations already running in other threads. Safe to call twice.
        """
        with self._lock:
            self._closed = True
            connections = list(self._connections)
        for connection in connections:
            connection.close()

    def __enter__(self) -> Ledger:
        """Return the ledger itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the ledger."""
        self.close()

    # -- budget enforcement -----------------------------------------------

    @staticmethod
    def _totals(db: sqlite3.Connection, policy: BudgetPolicy, now_us: int) -> WindowTotals:
        """Sum spend and live reservations; must run inside a transaction."""

        def spent(window: tuple[int, int]) -> int:
            row = db.execute(
                "SELECT COALESCE(SUM(cost_micros), 0) FROM calls"
                " WHERE started_us >= ? AND started_us < ?",
                window,
            ).fetchone()
            return int(row[0])

        def reserved(window: tuple[int, int]) -> int:
            row = db.execute(
                "SELECT COALESCE(SUM(estimated_micros), 0) FROM reservations"
                " WHERE created_us >= ? AND created_us < ? AND expires_us > ?",
                (*window, now_us),
            ).fetchone()
            return int(row[0])

        return WindowTotals(
            day_spent_micros=spent(policy.day),
            day_reserved_micros=reserved(policy.day),
            month_spent_micros=spent(policy.month),
            month_reserved_micros=reserved(policy.month),
        )

    def reserve(
        self,
        *,
        provider: str,
        model: str,
        estimated_micros: int,
        policy: BudgetPolicy,
        now_us: int,
        ttl_us: int,
        task: str | None = None,
    ) -> Reservation:
        """Atomically set budget aside for one call, or refuse.

        Inside a single ``BEGIN IMMEDIATE`` transaction this purges expired
        reservations, sums spend and live reservations for both windows, and
        inserts the reservation only when the estimate fits every limit.

        The TTL bounds how long a crashed process can block budget: once it
        passes, the leaked reservation is purged. It must exceed the duration of
        the slowest call, because an expired reservation no longer protects the
        budget of a call that is still running.

        Args:
            provider: Provider name.
            model: Model name.
            estimated_micros: Amount to set aside.
            policy: Windows and limits to enforce.
            now_us: Current time; must fall inside both windows.
            ttl_us: Lifetime of the reservation in microseconds.
            task: Optional task label.

        Returns:
            The stored reservation.

        Raises:
            BudgetExceeded: If the estimate does not fit. Nothing is reserved.
            LedgerError: If the database cannot be used.
        """
        if estimated_micros < 0:
            raise ValueError("estimated_micros must not be negative")
        if ttl_us <= 0:
            raise ValueError("ttl_us must be positive")
        reservation = Reservation(
            id=uuid.uuid4().hex,
            provider=provider,
            model=model,
            estimated_micros=estimated_micros,
            created_us=now_us,
            expires_us=now_us + ttl_us,
            task=task,
        )
        with self._transaction("IMMEDIATE") as db:
            db.execute("DELETE FROM reservations WHERE expires_us <= ?", (now_us,))
            violation = policy.violation(self._totals(db, policy, now_us), estimated_micros)
            if violation is None:
                db.execute(
                    "INSERT INTO reservations (id, created_us, expires_us, provider, model,"
                    " estimated_micros, task) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        reservation.id,
                        reservation.created_us,
                        reservation.expires_us,
                        provider,
                        model,
                        estimated_micros,
                        task,
                    ),
                )
        if violation is not None:
            raise BudgetExceeded(
                violation.describe(self._currency),
                provider=provider,
                model=model,
                estimated_micros=estimated_micros,
                scope=violation.scope,
                spent_micros=violation.spent_micros,
                reserved_micros=violation.reserved_micros,
                limit_micros=violation.limit_micros,
            )
        return reservation

    def settle(self, reservation_id: str, record: CallRecord) -> None:
        """Atomically replace a reservation with the settled call.

        This is a low-level primitive that replaces *the reservation id*, not
        *a live reservation*: budget enforcement lives in :meth:`reserve` and
        :class:`BudgetGuard`, not here. Settling an id that was never reserved
        (or was already settled) is the caller's problem. A reservation that
        expired in the meantime is settled all the same, on purpose: the call
        did happen, so its cost must reach the ledger.

        Args:
            reservation_id: Id of the reservation to release.
            record: The call to store; its ``id`` must be ``reservation_id``.

        Raises:
            LedgerError: If the reservation was already settled, or the database
                cannot be used. Nothing is changed in either case.
        """
        if record.id != reservation_id:
            raise ValueError("record.id must equal reservation_id")
        if record.status not in CALL_STATUSES:
            raise ValueError(f"unknown call status: {record.status!r}")
        with self._transaction("IMMEDIATE") as db:
            if db.execute("SELECT 1 FROM calls WHERE id = ?", (record.id,)).fetchone():
                raise LedgerError(f"reservation {record.id} was already settled")
            db.execute("DELETE FROM reservations WHERE id = ?", (record.id,))
            db.execute(
                f"INSERT INTO calls ({_CALL_COLUMNS})"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.started_us,
                    record.settled_us,
                    record.provider,
                    record.model,
                    record.input_tokens,
                    record.output_tokens,
                    record.cached_input_tokens,
                    record.cost_micros,
                    record.estimated_micros,
                    record.status,
                    record.task,
                    record.fallback_index,
                    record.latency_ms,
                    record.error,
                    json.dumps(dict(record.tags), sort_keys=True),
                ),
            )

    # -- reporting --------------------------------------------------------

    def totals(self, policy: BudgetPolicy, now_us: int) -> WindowTotals:
        """Return a consistent snapshot of spend and live reservations."""
        with self._transaction("DEFERRED") as db:
            return self._totals(db, policy, now_us)

    def reservations(self, *, now_us: int | None = None) -> list[Reservation]:
        """Return stored reservations, oldest first.

        Args:
            now_us: When given, leave out reservations expired at that time.
        """
        with self._transaction("DEFERRED") as db:
            rows = db.execute(
                "SELECT id, provider, model, estimated_micros, created_us, expires_us, task"
                " FROM reservations WHERE ? IS NULL OR expires_us > ?"
                " ORDER BY created_us, rowid",
                (now_us, now_us),
            ).fetchall()
        return [Reservation(*row) for row in rows]

    def records(
        self, *, since_us: int, until_us: int, task: str | None = None, limit: int = 100
    ) -> list[CallRecord]:
        """Return stored calls in ``[since_us, until_us)``, most recent first."""
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._transaction("DEFERRED") as db:
            rows = db.execute(
                f"SELECT {_CALL_COLUMNS} FROM calls"
                " WHERE started_us >= ? AND started_us < ? AND (? IS NULL OR task = ?)"
                " ORDER BY started_us DESC, rowid DESC LIMIT ?",
                (since_us, until_us, task, task, limit),
            ).fetchall()
        return [CallRecord(*(*row[:15], json.loads(row[15]))) for row in rows]

    def usage(self, *, since_us: int, until_us: int, task: str | None = None) -> UsageReport:
        """Aggregate calls in ``[since_us, until_us)`` by model and by task."""

        def query(db: sqlite3.Connection, key: str, group: str) -> list[tuple[Any, ...]]:
            return db.execute(
                f"SELECT {key},"
                " COALESCE(SUM(status IN ('settled', 'unreconciled')), 0),"
                " COALESCE(SUM(status = 'unreconciled'), 0),"
                " COALESCE(SUM(status IN ('failed', 'abandoned')), 0),"
                " COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),"
                " COALESCE(SUM(cached_input_tokens), 0), COALESCE(SUM(cost_micros), 0) AS cost"
                " FROM calls WHERE started_us >= ? AND started_us < ?"
                f" AND (? IS NULL OR task = ?) {group}",
                (since_us, until_us, task, task),
            ).fetchall()

        with self._transaction("DEFERRED") as db:
            total = query(db, "NULL", "")[0]
            models = query(
                db, "provider || '/' || model", "GROUP BY provider, model ORDER BY cost DESC, 1"
            )
            tasks = query(db, "task", "GROUP BY task ORDER BY cost DESC, 1")

        total_cost = int(total[-1])

        def row(values: tuple[Any, ...]) -> UsageRow:
            share = values[-1] / total_cost if total_cost else 0.0
            return UsageRow(
                key=values[0],
                calls=int(values[1]),
                unreconciled_calls=int(values[2]),
                failed_calls=int(values[3]),
                input_tokens=int(values[4]),
                output_tokens=int(values[5]),
                cached_input_tokens=int(values[6]),
                cost_micros=int(values[7]),
                share=float(share),
            )

        return UsageReport(
            since_us=since_us,
            until_us=until_us,
            total=row(total),
            by_model=tuple(map(row, models)),
            by_task=tuple(map(row, tasks)),
        )
