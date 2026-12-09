"""Calendar window bounds for daily/monthly budgets.

Windows are half-open ``[start_us, end_us)`` ranges of epoch microseconds in
the configured IANA timezone. Day and month boundaries are built by
constructing local midnight from the calendar date — never by adding a fixed
24 hours — so windows stay correct across daylight-saving transitions.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

from llm_budget_guard.errors import ConfigurationError

#: Upper bound used for open-ended reporting ranges (SQLite INTEGER maximum).
MAX_TIMESTAMP_US: int = 2**63 - 1

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
_EPOCH_NAIVE = datetime(1970, 1, 1)


def resolve_timezone(tz: str) -> tzinfo:
    """Return the zone called ``tz``, or raise ``ConfigurationError`` naming it.

    ``"UTC"`` never touches the timezone database, so the default works on
    platforms that ship none (Windows without the ``tzdata`` package).
    """
    if not isinstance(tz, str) or not tz:
        raise ConfigurationError(f"unknown timezone: {tz!r}")
    if tz == "UTC":
        return UTC
    try:
        return ZoneInfo(tz)
    except (KeyError, ValueError, OSError) as exc:
        raise ConfigurationError(f"unknown timezone: {tz!r}") from exc


def datetime_to_us(moment: datetime) -> int:
    """Convert an aware (or naive UTC) datetime to epoch microseconds.

    Uses exact integer arithmetic rather than float timestamps so window
    edges never drift by a microsecond.

    Args:
        moment: The instant to convert; naive values are read as UTC.

    Returns:
        Epoch microseconds.
    """
    if moment.tzinfo is None:
        delta = moment - _EPOCH_NAIVE
    else:
        delta = moment.astimezone(UTC).replace(tzinfo=None) - _EPOCH_NAIVE
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def _check_ts(ts_us: int) -> int:
    """Validate a timestamp argument shared by the ``*_bounds`` helpers."""
    if isinstance(ts_us, bool) or not isinstance(ts_us, int):
        raise TypeError(f"timestamp must be int microseconds, got {type(ts_us).__name__}")
    return ts_us


def day_bounds(ts_us: int, tz: str = "UTC") -> tuple[int, int]:
    """Return half-open ``[start_us, end_us)`` bounds of the calendar day.

    Args:
        ts_us: Any instant inside the day, as epoch microseconds.
        tz: IANA timezone name (``"UTC"`` by default).

    Returns:
        ``(start_us, end_us)`` with ``start_us`` at local midnight and
        ``end_us`` at the next local midnight.
    """
    _check_ts(ts_us)
    zone = resolve_timezone(tz)
    local = (_EPOCH_UTC + timedelta(microseconds=ts_us)).astimezone(zone)
    start = datetime(local.year, local.month, local.day, tzinfo=zone)
    tomorrow = start.date() + timedelta(days=1)
    end = datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=zone)
    return datetime_to_us(start), datetime_to_us(end)


def month_bounds(ts_us: int, tz: str = "UTC") -> tuple[int, int]:
    """Return half-open ``[start_us, end_us)`` bounds of the calendar month.

    Args:
        ts_us: Any instant inside the month, as epoch microseconds.
        tz: IANA timezone name (``"UTC"`` by default).

    Returns:
        ``(start_us, end_us)`` with ``start_us`` at local midnight on the
        first of the month and ``end_us`` at local midnight on the first of
        the next month.
    """
    _check_ts(ts_us)
    zone = resolve_timezone(tz)
    local = (_EPOCH_UTC + timedelta(microseconds=ts_us)).astimezone(zone)
    start = datetime(local.year, local.month, 1, tzinfo=zone)
    if local.month == 12:
        end = datetime(local.year + 1, 1, 1, tzinfo=zone)
    else:
        end = datetime(local.year, local.month + 1, 1, tzinfo=zone)
    return datetime_to_us(start), datetime_to_us(end)


def last_days_bounds(ts_us: int, days: int, tz: str = "UTC") -> tuple[int, int]:
    """Return bounds covering the last ``days`` calendar days, today included.

    Args:
        ts_us: The current instant, as epoch microseconds.
        days: Number of calendar days; ``1`` means "today".
        tz: IANA timezone name (``"UTC"`` by default).

    Returns:
        ``(start_us, end_us)`` ending at the next local midnight.

    Raises:
        ConfigurationError: If ``days`` is not positive or reaches back
            further than the calendar allows.
    """
    if days < 1:
        raise ConfigurationError(f"days must be at least 1, got {days}")
    zone = resolve_timezone(tz)
    _, end_us = day_bounds(ts_us, tz)
    today = (_EPOCH_UTC + timedelta(microseconds=ts_us)).astimezone(zone).date()
    try:
        first = today - timedelta(days=days - 1)
        start = datetime(first.year, first.month, first.day, tzinfo=zone)
        return datetime_to_us(start), end_us
    except OverflowError:
        raise ConfigurationError(f"days is out of range: {days}") from None


def parse_instant(text: str, tz: str = "UTC") -> int:
    """Parse an ISO 8601 date or date-time into epoch microseconds.

    Args:
        text: For example ``"2025-02-01"`` or ``"2025-02-01T12:00:00+00:00"``.
        tz: Timezone applied to values without an explicit offset.

    Returns:
        Epoch microseconds.

    Raises:
        ConfigurationError: If ``text`` is not a valid ISO 8601 value.
    """
    try:
        moment = datetime.fromisoformat(text)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=resolve_timezone(tz))
        return datetime_to_us(moment)
    except (ValueError, OverflowError):
        raise ConfigurationError(f"invalid ISO 8601 date or time: {text!r}") from None


def all_time_bounds() -> tuple[int, int]:
    """Return a half-open range covering every record ever stored."""
    return 0, MAX_TIMESTAMP_US
