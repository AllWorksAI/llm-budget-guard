"""Races between threads and between processes for a budget that fits k calls."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from helpers import FakeClock, child_env, make_config, openai_response
from llm_budget_guard import BudgetExceeded, BudgetGuard, Ledger, Usage
from llm_budget_guard.windows import all_time_bounds

# Every call in this module is estimated at exactly 100 micros.
CALL_COST = 100


@pytest.mark.parametrize("settle", [False, True], ids=["in-flight", "settled"])
def test_threads_racing_for_k_slots(tmp_path: Path, clock: FakeClock, settle: bool) -> None:
    threads, fits = 24, 7
    config = make_config(tmp_path, daily_budget_micros=fits * CALL_COST + CALL_COST - 1)
    barrier = threading.Barrier(threads)

    with BudgetGuard(config, clock=clock) as guard:

        def worker(_: int) -> str:
            barrier.wait(30)
            try:
                held = guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
            except BudgetExceeded:
                return "blocked"
            if settle:
                guard.settle(held, Usage(100, 0))
            return "ok"

        with ThreadPoolExecutor(threads) as pool:
            outcomes = Counter(pool.map(worker, range(threads)))

        assert outcomes == {"ok": fits, "blocked": threads - fits}
        snapshot = guard.remaining()
        assert snapshot.spent_micros == (fits * CALL_COST if settle else 0)
        assert snapshot.reserved_micros == (0 if settle else fits * CALL_COST)


def test_threads_share_released_budget_without_overshooting(
    tmp_path: Path, clock: FakeClock
) -> None:
    """Calls cost less than estimated, so released budget admits further calls."""
    limit, actual = 1000, 40
    config = make_config(tmp_path, daily_budget_micros=limit)
    observed: list[int] = []
    requests: list[int] = []
    broken = threading.Event()

    with BudgetGuard(config, clock=clock) as guard:

        def request(provider: str, model: str) -> dict[str, object]:
            snapshot = guard.remaining()
            observed.append(snapshot.spent_micros + snapshot.reserved_micros)
            requests.append(1)
            return openai_response(actual, 0)

        def worker(_: int) -> None:
            while not broken.is_set():
                try:
                    guard.call(
                        provider="acme",
                        model="large",
                        request=request,
                        estimate_input_tokens=CALL_COST,
                        max_output_tokens=0,
                    )
                except BudgetExceeded as exc:
                    if exc.reserved_micros == 0:
                        return
                except BaseException:
                    broken.set()  # stop the others instead of spinning forever
                    raise

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(worker, range(8)))
        snapshot = guard.remaining()
        stored = guard.records(limit=1000)

    assert max(observed) <= limit
    # Nothing is in flight, so a further call must be denied on spend alone.
    assert limit - CALL_COST < snapshot.spent_micros <= limit
    assert snapshot.reserved_micros == 0
    assert len(requests) == len(stored) == snapshot.spent_micros // actual


# Written to a temporary directory and run by separate interpreters. Each process
# opens the ledger only after the starting signal, so they also race to create it.
# The trace callback runs before each statement and pauses at the points where a
# non-atomic implementation would be vulnerable: it turns a window of microseconds
# between check and insert into one that competing processes reliably hit.
DRIVER = """
import sys
import time
from pathlib import Path

from llm_budget_guard import BudgetExceeded, BudgetGuard, GuardConfig, Price, PriceCatalog, Usage


def pause(statement: str) -> None:
    if statement.startswith(("BEGIN", "INSERT")):
        time.sleep(0.001)


def main() -> None:
    path, limit, attempts, now_us, mode = sys.argv[1:]
    config = GuardConfig(
        db_path=Path(path),
        daily_budget_micros=int(limit),
        prices=PriceCatalog({"acme/large": Price(1, 1)}),
    )
    print("ready", flush=True)
    sys.stdin.readline()
    succeeded = 0
    with BudgetGuard(config, clock=lambda: int(now_us)) as guard:
        guard.ledger._connection().raw.set_trace_callback(pause)
        for _ in range(int(attempts)):
            try:
                held = guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
            except BudgetExceeded:
                continue
            succeeded += 1
            if mode == "settle":
                guard.settle(held, Usage(100, 0))
    print(succeeded, flush=True)


main()
"""


def race_processes(
    directory: Path, *, processes: int, limit: int, attempts: int, now_us: int, mode: str
) -> list[int]:
    """Race processes for the budget; return the number of successes of each."""
    driver = directory / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    command = [
        sys.executable,
        str(driver),
        str(directory / "ledger.db"),
        str(limit),
        str(attempts),
        str(now_us),
        mode,
    ]
    children = [
        subprocess.Popen(
            command,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(processes)
    ]
    try:
        for child in children:
            assert child.stdout is not None
            assert child.stdout.readline().strip() == "ready"
        for child in children:
            assert child.stdin is not None
            child.stdin.write("go\n")
            child.stdin.flush()
        results = []
        for child in children:
            out, err = child.communicate(timeout=60)
            assert child.returncode == 0, err
            results.append(int(out))
        return results
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()


@pytest.mark.parametrize("mode", ["hold", "settle"])
def test_processes_racing_for_k_slots(tmp_path: Path, clock: FakeClock, mode: str) -> None:
    processes, attempts, fits = 8, 25, 60
    limit = fits * CALL_COST + CALL_COST // 2
    successes = race_processes(
        tmp_path, processes=processes, limit=limit, attempts=attempts, now_us=clock(), mode=mode
    )

    assert processes * attempts > 3 * fits, "the race must be oversubscribed"
    assert sum(successes) == fits
    since, until = all_time_bounds()
    with Ledger(tmp_path / "ledger.db") as ledger:
        spent = ledger.usage(since_us=since, until_us=until).total
        held = ledger.reservations()
    if mode == "settle":
        assert (spent.calls, len(held)) == (fits, 0)
    else:
        assert (spent.calls, len(held)) == (0, fits)
    assert spent.cost_micros + sum(item.estimated_micros for item in held) == fits * CALL_COST
    assert fits * CALL_COST <= limit


def test_one_slot_is_won_by_exactly_one_process(tmp_path: Path, clock: FakeClock) -> None:
    successes = race_processes(
        tmp_path, processes=8, limit=CALL_COST, attempts=1, now_us=clock(), mode="hold"
    )
    assert sorted(successes) == [0] * 7 + [1]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_forked_child_does_not_reuse_the_parent_connection(
    guard: BudgetGuard,
) -> None:
    guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
    parent_connection = guard.ledger._connection()
    child = os.fork()
    if child == 0:  # pragma: no cover - runs in the child process
        try:
            fresh = guard.ledger._connection()
            guard.reserve("acme", "large", input_tokens=100, max_output_tokens=0)
            os._exit(0 if fresh is not parent_connection else 3)
        finally:
            os._exit(4)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert guard.ledger._connection() is parent_connection
    assert guard.remaining().reserved_micros == 200
