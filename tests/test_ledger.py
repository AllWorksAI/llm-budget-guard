"""Ledger storage: persistence, atomic settlement, expiry and failure modes."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from helpers import FakeClock, child_env, make_config, us
from llm_budget_guard import BudgetExceeded, BudgetGuard, CallRecord, Ledger, LedgerError, Usage
from llm_budget_guard.ledger import SCHEMA_VERSION, BudgetPolicy, Reservation

NOW = us(2025, 3, 10, 12)
DAY = (us(2025, 3, 10), us(2025, 3, 11))
MONTH = (us(2025, 3, 1), us(2025, 4, 1))
POLICY = BudgetPolicy(day=DAY, month=MONTH, daily_limit_micros=100, monthly_limit_micros=250)
TTL = 60_000_000


def reserve(ledger: Ledger, amount: int, now_us: int = NOW, policy: BudgetPolicy = POLICY):
    return ledger.reserve(
        provider="acme",
        model="large",
        estimated_micros=amount,
        policy=policy,
        now_us=now_us,
        ttl_us=TTL,
    )


def record_for(reservation: Reservation, cost: int) -> CallRecord:
    return CallRecord(
        id=reservation.id,
        started_us=reservation.created_us,
        settled_us=reservation.created_us + 5,
        provider=reservation.provider,
        model=reservation.model,
        input_tokens=1,
        output_tokens=2,
        cached_input_tokens=3,
        cost_micros=cost,
        estimated_micros=reservation.estimated_micros,
        status="settled",
        tags={"env": "test"},
    )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "nested" / "dir" / "ledger.db"


def test_creates_directories_and_uses_wal(path: Path) -> None:
    with Ledger(path, busy_timeout_ms=1234) as ledger:
        with ledger._transaction("DEFERRED") as db:
            assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            assert db.execute("PRAGMA synchronous").fetchone() == (1,)
            assert db.execute("PRAGMA busy_timeout").fetchone() == (1234,)
            assert db.isolation_level is None
        assert path.is_file()


def test_reserve_fills_the_limit_exactly_and_no_further(path: Path) -> None:
    with Ledger(path) as ledger:
        reserve(ledger, 60)
        reserve(ledger, 40)
        with pytest.raises(BudgetExceeded) as caught:
            reserve(ledger, 1)
        assert len(ledger.reservations()) == 2
    denial = caught.value
    assert (denial.scope, denial.limit_micros) == ("daily", 100)
    assert (denial.spent_micros, denial.reserved_micros, denial.estimated_micros) == (0, 100, 1)
    assert "daily budget exceeded" in str(denial)


def test_monthly_limit_applies_across_days(path: Path) -> None:
    with Ledger(path) as ledger:
        for day in (7, 8):
            policy = replace(POLICY, day=(us(2025, 3, day), us(2025, 3, day + 1)))
            held = reserve(ledger, 100, us(2025, 3, day, 12), policy)
            ledger.settle(held.id, record_for(held, 100))
        reserve(ledger, 50)
        with pytest.raises(BudgetExceeded) as caught:
            reserve(ledger, 1)
    assert (caught.value.scope, caught.value.spent_micros) == ("monthly", 200)


def test_settle_swaps_reservation_for_call(path: Path) -> None:
    with Ledger(path) as ledger:
        held = reserve(ledger, 80)
        record = record_for(held, 30)
        ledger.settle(held.id, record)
        assert ledger.reservations() == []
        assert ledger.records(since_us=DAY[0], until_us=DAY[1]) == [record]
        totals = ledger.totals(POLICY, NOW)
    assert (totals.day_spent_micros, totals.day_reserved_micros) == (30, 0)


def test_reserve_and_settle_each_run_in_one_immediate_transaction(path: Path) -> None:
    with Ledger(path) as ledger:
        statements: list[str] = []
        ledger._connection().raw.set_trace_callback(statements.append)

        def verbs() -> list[str]:
            found = [" ".join(statement.split()[:2]) for statement in statements]
            statements.clear()
            return [found[0], *(verb.split()[0] for verb in found[1:])]

        held = reserve(ledger, 80)
        selects = ["SELECT"] * 4
        assert verbs() == ["BEGIN IMMEDIATE", "DELETE", *selects, "INSERT", "COMMIT"]
        with pytest.raises(BudgetExceeded):
            reserve(ledger, 80)
        assert verbs() == ["BEGIN IMMEDIATE", "DELETE", *selects, "COMMIT"]
        ledger.settle(held.id, record_for(held, 30))
        assert verbs() == ["BEGIN IMMEDIATE", "SELECT", "DELETE", "INSERT", "COMMIT"]


def test_settling_twice_is_refused_and_counts_once(path: Path) -> None:
    with Ledger(path) as ledger:
        held = reserve(ledger, 80)
        ledger.settle(held.id, record_for(held, 30))
        with pytest.raises(LedgerError, match="already settled"):
            ledger.settle(held.id, record_for(held, 50))
        assert ledger.totals(POLICY, NOW).day_spent_micros == 30


def test_failed_settlement_rolls_back_the_release(path: Path) -> None:
    with Ledger(path) as ledger:
        held = reserve(ledger, 80)
        # The insert violates a constraint after the delete has been executed.
        with pytest.raises(LedgerError):
            ledger.settle(held.id, record_for(held, -1))
        assert [item.id for item in ledger.reservations()] == [held.id]
        assert ledger.totals(POLICY, NOW).day_spent_micros == 0
        ledger.settle(held.id, record_for(held, 10))


def test_settle_validates_the_record(path: Path) -> None:
    with Ledger(path) as ledger:
        held = reserve(ledger, 1)
        with pytest.raises(ValueError, match=r"record\.id"):
            ledger.settle("other", record_for(held, 1))
        with pytest.raises(ValueError, match="status"):
            ledger.settle(held.id, replace(record_for(held, 1), status="done"))


def test_expired_reservation_is_ignored_then_purged(path: Path) -> None:
    with Ledger(path) as ledger:
        leaked = reserve(ledger, 100)
        assert leaked.expires_us == NOW + TTL
        with pytest.raises(BudgetExceeded):
            reserve(ledger, 100, NOW + TTL - 1)
        assert ledger.totals(POLICY, NOW + TTL).day_reserved_micros == 0
        assert len(ledger.reservations()) == 1, "reading does not purge"
        assert ledger.reservations(now_us=NOW + TTL) == []
        fresh = reserve(ledger, 100, NOW + TTL)
        assert [item.id for item in ledger.reservations()] == [fresh.id]


def test_purge_is_kept_even_when_the_reservation_is_denied(path: Path) -> None:
    with Ledger(path) as ledger:
        reserve(ledger, 100)
        with pytest.raises(BudgetExceeded):
            reserve(ledger, 101, NOW + TTL)
        assert ledger.reservations() == []


def test_late_settlement_after_expiry_still_books_the_cost(path: Path) -> None:
    with Ledger(path) as ledger:
        slow = reserve(ledger, 100)
        reserve(ledger, 100, NOW + TTL)
        ledger.settle(slow.id, record_for(slow, 90))
        totals = ledger.totals(POLICY, NOW + TTL)
    assert (totals.day_spent_micros, totals.day_reserved_micros) == (90, 100)


def test_spend_persists_across_restart(tmp_path: Path, clock: FakeClock) -> None:
    config = make_config(tmp_path)
    with BudgetGuard(config, clock=clock) as guard:
        with guard.charge("acme", "large", input_tokens=700, max_output_tokens=0) as held:
            guard.settle(held, Usage(700, 0))
        before = (guard.remaining(), guard.records(), guard.usage())
    with BudgetGuard(config, clock=clock) as guard:
        assert (guard.remaining(), guard.records(), guard.usage()) == before
        assert guard.remaining().spent_micros == 700
        with pytest.raises(BudgetExceeded):
            guard.reserve("acme", "large", input_tokens=301, max_output_tokens=0)


KILLED_MID_CALL = """
import os, sys
from pathlib import Path
from helpers import make_config
from llm_budget_guard import BudgetGuard

guard = BudgetGuard(make_config(Path(sys.argv[1])), clock=lambda: int(sys.argv[2]))
guard.call(
    provider="acme", model="large", estimate_input_tokens=900, max_output_tokens=0,
    request=lambda provider, model: os._exit(9),
)
"""


def test_process_killed_mid_call_leaves_reservation_that_expires(
    tmp_path: Path, clock: FakeClock
) -> None:
    env = child_env()
    env["PYTHONPATH"] += f"{';' if sys.platform == 'win32' else ':'}{Path(__file__).parent}"
    child = subprocess.run(
        [sys.executable, "-c", KILLED_MID_CALL, str(tmp_path), str(clock())],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert child.returncode == 9, child.stderr
    with BudgetGuard(make_config(tmp_path), clock=clock) as guard:
        assert guard.remaining().reserved_micros == 900
        assert guard.records() == []
        with pytest.raises(BudgetExceeded):
            guard.reserve("acme", "large", input_tokens=200, max_output_tokens=0)
        clock.advance(seconds=guard.config.reservation_ttl_seconds)
        assert guard.remaining().reserved_micros == 0
        guard.reserve("acme", "large", input_tokens=1000, max_output_tokens=0)


def test_newer_schema_is_refused_and_left_alone(path: Path) -> None:
    Ledger(path).close()
    newer = str(SCHEMA_VERSION + 1)
    db = sqlite3.connect(path)
    db.execute("UPDATE meta SET value = ?", (newer,))
    db.commit()
    db.close()
    with pytest.raises(LedgerError, match=f"schema version {newer}.*upgrade"):
        Ledger(path)
    db = sqlite3.connect(path)
    assert db.execute("SELECT value FROM meta").fetchall() == [(newer,)]
    db.close()


def test_unrecognised_schema_is_refused(path: Path) -> None:
    Ledger(path).close()
    db = sqlite3.connect(path)
    db.execute("DELETE FROM meta")
    db.commit()
    db.close()
    with pytest.raises(LedgerError, match="unrecognised schema"):
        Ledger(path)


def test_unusable_paths(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a database" * 100)
    for bad in (garbage, tmp_path, garbage / "below" / "ledger.db", ":memory:", ""):
        with pytest.raises(LedgerError):
            Ledger(bad)


def test_locked_database_fails_closed_after_the_busy_timeout(path: Path) -> None:
    with Ledger(path, busy_timeout_ms=20) as ledger:
        blocker = sqlite3.connect(path, isolation_level=None)
        blocker.execute("BEGIN IMMEDIATE")
        with pytest.raises(LedgerError, match="locked"):
            reserve(ledger, 1)
        assert ledger.totals(POLICY, NOW).day_spent_micros == 0, "readers are not blocked"
        blocker.execute("ROLLBACK")
        blocker.close()
        reserve(ledger, 1)


def test_closed_ledger_raises_in_every_thread(path: Path) -> None:
    ledger = Ledger(path)
    in_thread = threading.Event()
    closed = threading.Event()
    errors: list[str] = []

    def worker() -> None:
        ledger.reservations()
        in_thread.set()
        closed.wait(10)
        try:
            ledger.reservations()
        except LedgerError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=worker)
    thread.start()
    assert in_thread.wait(10)
    ledger.close()
    ledger.close()
    closed.set()
    thread.join()
    assert len(errors) == 1
    assert "is closed" in errors[0]
    with pytest.raises(LedgerError, match="is closed"):
        reserve(ledger, 1)


def test_connections_of_finished_threads_are_released(path: Path) -> None:
    with Ledger(path) as ledger:
        for _ in range(20):
            thread = threading.Thread(target=ledger.reservations)
            thread.start()
            thread.join()
        assert len(ledger._connections) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes do not apply")
def test_new_ledger_file_is_owner_only_and_pre_existing_keeps_its_mode(path: Path) -> None:
    with Ledger(path):
        pass
    assert (path.stat().st_mode & 0o777) == 0o600
    path.chmod(0o644)
    with Ledger(path):
        pass
    assert (path.stat().st_mode & 0o777) == 0o644


@pytest.mark.parametrize("timeout", [1.5, True])
def test_busy_timeout_ms_must_be_a_real_int(path: Path, timeout: Any) -> None:
    with pytest.raises(ValueError, match="busy_timeout_ms"):
        Ledger(path, busy_timeout_ms=timeout)


def test_usage_report_filters_by_time_and_task(path: Path) -> None:
    with Ledger(path) as ledger:
        for offset, (cost, task) in enumerate([(10, "a"), (30, "b"), (60, None)]):
            held = reserve(ledger, cost, NOW + offset)
            ledger.settle(held.id, replace(record_for(held, cost), task=task))
        report = ledger.usage(since_us=NOW, until_us=NOW + 3)
        assert (report.total.calls, report.total.cost_micros) == (3, 100)
        assert [(r.key, r.cost_micros, r.share) for r in report.by_task] == [
            (None, 60, 0.6),
            ("b", 30, 0.3),
            ("a", 10, 0.1),
        ]
        assert ledger.usage(since_us=NOW, until_us=NOW + 2).total.cost_micros == 40
        assert ledger.usage(since_us=NOW, until_us=NOW + 3, task="b").total.cost_micros == 30
        empty = ledger.usage(since_us=0, until_us=1)
        assert (empty.total.calls, empty.total.share, empty.by_model) == (0, 0.0, ())
        newest = ledger.records(since_us=NOW, until_us=NOW + 3, limit=2)
        assert [r.cost_micros for r in newest] == [60, 30]
        with pytest.raises(ValueError, match="limit"):
            ledger.records(since_us=0, until_us=1, limit=0)
