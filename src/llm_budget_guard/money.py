"""Integer micro-unit money helpers.

All money in llm-budget-guard is stored and computed as integer micro-units
of the configured currency: ``1 unit = 1_000_000 micros``. Floating point
numbers are never used for money once parsed: :func:`to_micros` converts a
human-written amount to micros (rounding half-up), and all later arithmetic
stays in integers until :func:`from_micros` / :func:`format_money` render a
value for display.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

#: Number of micro-units in one currency unit.
MICROS: int = 1_000_000

#: Largest amount the ledger can store (SQLite INTEGER maximum).
MAX_MICROS: int = 2**63 - 1

_MAX_AMOUNT = Decimal(MAX_MICROS // MICROS)
_VALUE_TYPES = "str, int, float or Decimal"


def to_micros(value: str | int | float | Decimal) -> int:
    """Convert a human-written monetary amount to integer micro-units.

    Accepts ``"1.25"``, ``1`` (whole units), ``1.25`` and
    ``Decimal("1.25")``. The result is rounded half-up to the nearest micro.

    Args:
        value: The amount in whole currency units.

    Returns:
        The amount in micro-units as an ``int``.

    Raises:
        TypeError: If ``value`` is a ``bool`` or not a ``str``/``int``/
            ``float``/``Decimal``.
        ValueError: If ``value`` is negative, not a number, not finite
            (``NaN``/infinity), or too large to store.
    """
    if isinstance(value, bool):
        raise TypeError(f"monetary value must be {_VALUE_TYPES}, got bool")
    if isinstance(value, int):
        amount = Decimal(value)
    elif isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"monetary value must be finite, got {value!r}")
        amount = Decimal(str(value))
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("monetary value must not be empty")
        try:
            amount = Decimal(text)
        except InvalidOperation:
            raise ValueError(f"invalid monetary value: {value!r}") from None
        if amount.is_nan() or amount.is_infinite():
            raise ValueError(f"monetary value must be finite, got {value!r}")
    elif isinstance(value, Decimal):
        amount = value
        if amount.is_nan() or amount.is_infinite():
            raise ValueError(f"monetary value must be finite, got {value!r}")
    else:
        raise TypeError(f"monetary value must be {_VALUE_TYPES}, got {type(value).__name__}")
    if amount < 0:
        raise ValueError(f"monetary value must not be negative, got {value!r}")
    if amount > _MAX_AMOUNT:
        raise ValueError("monetary value is too large")
    return int((amount * MICROS).to_integral_value(rounding=ROUND_HALF_UP))


def from_micros(micros: int) -> Decimal:
    """Convert integer micro-units back to an exact ``Decimal`` amount.

    Args:
        micros: Micro-units (may be negative for over-budget remainders).

    Returns:
        The exact amount in whole currency units.

    Raises:
        TypeError: If ``micros`` is a ``bool`` or not an ``int``.
    """
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise TypeError(f"micro-units must be int, got {type(micros).__name__}")
    return Decimal(micros) / MICROS


def format_money(micros: int, currency: str = "USD") -> str:
    """Format micro-units for human display.

    Keeps 6 decimals when the value needs them, trims trailing zeros, but
    always keeps at least 2 decimals (``"$1.20"``, never ``"$1.2"``). USD is
    rendered with a ``$`` prefix (``"$1.234567"``); any other currency is
    rendered as a suffix (``"1.234567 XYZ"``).

    Args:
        micros: Micro-units to format (may be negative).
        currency: ISO currency code, ``"USD"`` by default.

    Returns:
        The formatted amount.

    Raises:
        TypeError: If ``micros`` is a ``bool`` or not an ``int``, or
            ``currency`` is not a ``str``.
        ValueError: If ``currency`` is empty.
    """
    if isinstance(micros, bool) or not isinstance(micros, int):
        raise TypeError(f"micro-units must be int, got {type(micros).__name__}")
    if not isinstance(currency, str):
        raise TypeError(f"currency must be str, got {type(currency).__name__}")
    if not currency:
        raise ValueError("currency must not be empty")
    sign = "-" if micros < 0 else ""
    whole, frac = divmod(abs(micros), MICROS)
    digits = f"{frac:06d}".rstrip("0").ljust(2, "0")
    body = f"{whole}.{digits}"
    if currency == "USD":
        return f"{sign}${body}"
    return f"{sign}{body} {currency}"
