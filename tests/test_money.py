"""Money helpers."""

from __future__ import annotations

from decimal import Decimal

import pytest

from llm_budget_guard import MICROS, format_money, from_micros, to_micros


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1.25", 1_250_000),
        (" 1.25 ", 1_250_000),
        (1.25, 1_250_000),
        (Decimal("1.25"), 1_250_000),
        (3, 3 * MICROS),
        (0, 0),
        (0.1, 100_000),
        ("0.0000005", 1),
        ("0.00000049", 0),
        ("0.0000015", 2),
        ("0.0000025", 3),
    ],
)
def test_to_micros_is_exact_and_rounds_half_up(value: object, expected: int) -> None:
    assert to_micros(value) == expected


@pytest.mark.parametrize(
    "value",
    ["", "abc", "NaN", "inf", "-1", -0.01, float("nan"), float("inf"), Decimal("sNaN"), "1e30"],
)
def test_to_micros_rejects_bad_amounts(value: object) -> None:
    with pytest.raises(ValueError, match="monetary value"):
        to_micros(value)


def test_to_micros_rejects_huge_exponent_quickly() -> None:
    with pytest.raises(ValueError, match="too large"):
        to_micros("1e999999")


@pytest.mark.parametrize("value", [True, None, [1]])
def test_to_micros_rejects_wrong_types(value: object) -> None:
    with pytest.raises(TypeError):
        to_micros(value)


def test_from_micros_round_trips_exactly() -> None:
    assert from_micros(1_234_567) == Decimal("1.234567")
    assert from_micros(-5) == Decimal("-0.000005")
    assert to_micros(from_micros(987_654_321)) == 987_654_321
    with pytest.raises(TypeError):
        from_micros(1.5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("micros", "currency", "expected"),
    [
        (1_234_567, "USD", "$1.234567"),
        (1_234_567, "XYZ", "1.234567 XYZ"),
        (1_200_000, "USD", "$1.20"),
        (1_230_000, "USD", "$1.23"),
        (1_234_000, "USD", "$1.234"),
        (0, "USD", "$0.00"),
        (1, "EUR", "0.000001 EUR"),
        (-1_500_000, "USD", "-$1.50"),
    ],
)
def test_format_money(micros: int, currency: str, expected: str) -> None:
    assert format_money(micros, currency) == expected


def test_format_money_rejects_bad_input() -> None:
    with pytest.raises(TypeError):
        format_money(1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="currency"):
        format_money(1, "")
