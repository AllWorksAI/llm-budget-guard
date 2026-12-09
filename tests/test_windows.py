"""Calendar windows, including daylight-saving transitions."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import pytest

from helpers import us
from llm_budget_guard import ConfigurationError
from llm_budget_guard.windows import (
    all_time_bounds,
    day_bounds,
    last_days_bounds,
    month_bounds,
    parse_instant,
    resolve_timezone,
)

HOUR = 3_600_000_000


def _require_zone(name: str) -> None:
    """Skip where the platform ships no timezone database."""
    try:
        ZoneInfo(name)
    except KeyError:
        pytest.skip(f"timezone database has no {name}")


def test_utc_day_is_half_open() -> None:
    start, end = us(2025, 3, 10), us(2025, 3, 11)
    assert day_bounds(start, "UTC") == (start, end)
    assert day_bounds(end - 1, "UTC") == (start, end)
    assert day_bounds(end, "UTC") == (end, us(2025, 3, 12))


def test_utc_month_bounds_including_leap_february_and_december() -> None:
    assert month_bounds(us(2024, 2, 29, 23), "UTC") == (us(2024, 2, 1), us(2024, 3, 1))
    assert month_bounds(us(2024, 12, 31, 23, 59, 59), "UTC") == (us(2024, 12, 1), us(2025, 1, 1))


def test_spring_forward_day_has_23_hours() -> None:
    _require_zone("America/New_York")
    start, end = day_bounds(us(2025, 3, 9, 12), "America/New_York")
    assert (start, end) == (us(2025, 3, 9, 5), us(2025, 3, 10, 4))
    assert end - start == 23 * HOUR


def test_fall_back_day_has_25_hours() -> None:
    _require_zone("America/New_York")
    start, end = day_bounds(us(2025, 11, 2, 12), "America/New_York")
    assert end - start == 25 * HOUR


def test_days_stay_contiguous_when_midnight_does_not_exist() -> None:
    # Clocks in Santiago jump from 24:00 to 01:00, so the day starts at 01:00.
    _require_zone("America/Santiago")
    cursor = us(2024, 9, 5, 12)
    _, end = day_bounds(cursor, "America/Santiago")
    lengths = []
    for _ in range(6):
        next_start, next_end = day_bounds(end, "America/Santiago")
        assert next_start == end
        lengths.append((next_end - next_start) // HOUR)
        end = next_end
    assert sorted(lengths) == [23, 24, 24, 24, 24, 24]


def test_local_day_differs_from_utc_day() -> None:
    _require_zone("Asia/Tokyo")
    assert day_bounds(us(2025, 3, 10, 16), "Asia/Tokyo") == (
        us(2025, 3, 10, 15),
        us(2025, 3, 11, 15),
    )
    assert month_bounds(us(2025, 2, 28, 16), "Asia/Tokyo")[0] == us(2025, 2, 28, 15)


@pytest.mark.parametrize("name", ["", "Mars/Olympus", "../etc/passwd", "America", None])
def test_unknown_timezone_is_a_configuration_error(name: object) -> None:
    with pytest.raises(ConfigurationError, match="unknown timezone"):
        resolve_timezone(name)  # type: ignore[arg-type]


def test_timestamps_must_be_integers() -> None:
    with pytest.raises(TypeError):
        day_bounds(1.5, "UTC")  # type: ignore[arg-type]


def test_last_days_bounds_counts_today() -> None:
    now = us(2025, 3, 1, 12)
    assert last_days_bounds(now, 1) == (us(2025, 3, 1), us(2025, 3, 2))
    assert last_days_bounds(now, 3) == (us(2025, 2, 27), us(2025, 3, 2))
    for bad in (0, 10**9):
        with pytest.raises(ConfigurationError, match="days"):
            last_days_bounds(now, bad)


def test_parse_instant() -> None:
    assert parse_instant("2025-02-01") == us(2025, 2, 1)
    assert parse_instant("2025-02-01T12:00:00+02:00") == us(2025, 2, 1, 10)
    with pytest.raises(ConfigurationError, match="ISO 8601"):
        parse_instant("yesterday")


def test_all_time_bounds_cover_everything() -> None:
    start, end = all_time_bounds()
    assert start == 0
    assert end > us(9999, 12, 31)
