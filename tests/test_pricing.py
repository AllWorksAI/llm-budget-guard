"""Price catalogue: cost arithmetic, lookup precedence, parsing."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

import pytest

from helpers import make_config
from llm_budget_guard import BudgetGuard, ConfigurationError, Price, PriceCatalog, Usage

USAGE = Usage(input_tokens=1000, output_tokens=500, cached_input_tokens=2000)


def test_cost_sums_input_output_and_cached_rates() -> None:
    price = Price(Decimal("0.15"), Decimal("0.60"), Decimal("0.075"))
    assert price.cost_micros(USAGE) == 150 + 300 + 150


def test_cached_tokens_use_input_rate_without_cached_price() -> None:
    assert Price(Decimal("0.15"), Decimal("0.60")).cost_micros(USAGE) == 150 + 300 + 300


def test_explicit_zero_cached_price_is_free() -> None:
    assert Price(Decimal("0.15"), Decimal("0.60"), Decimal(0)).cost_micros(USAGE) == 450


def test_fractions_of_a_micro_round_up_once_per_call() -> None:
    price = Price(Decimal("0.15"), Decimal("0.15"))
    assert price.cost_micros(Usage(1, 0)) == 1
    assert price.cost_micros(Usage(1, 1)) == 1
    assert price.cost_micros(Usage(0, 0)) == 0


def test_price_accepts_numbers_and_strings_exactly() -> None:
    price = Price(0.1, "0.2", 1)  # type: ignore[arg-type]
    assert price == Price(Decimal("0.1"), Decimal("0.2"), Decimal(1))


@pytest.mark.parametrize("bad", [-1, "NaN", "inf", "x", True, None, "1e9", [1]])
def test_invalid_rates_are_rejected(bad: object) -> None:
    with pytest.raises(ConfigurationError, match="output_per_mtok"):
        Price(Decimal(1), bad)  # type: ignore[arg-type]


def test_price_catalogue_change_changes_cost_for_same_tokens(tmp_path: Path) -> None:
    costs = []
    for rate in ("1", "3"):
        prices = PriceCatalog({"acme/large": Price(Decimal(rate), Decimal(rate))})
        config = make_config(tmp_path, prices=prices, daily_budget_micros=None)
        with BudgetGuard(config) as guard:
            reservation = guard.reserve("acme", "large", input_tokens=100, max_output_tokens=10)
            costs.append(guard.settle(reservation, Usage(100, 10)).cost_micros)
            stored = guard.records()
    assert costs == [110, 330]
    # Past calls keep the cost they were booked with.
    assert sorted(record.cost_micros for record in stored) == [110, 330]


def _labelled(**rates: int) -> PriceCatalog:
    return PriceCatalog({key: Price(Decimal(rate), Decimal(0)) for key, rate in rates.items()})


def test_wildcard_precedence() -> None:
    catalog = _labelled(**{"a/m": 1, "a/*": 2, "*/m": 3, "*/*": 4})

    def key_for(provider: str, model: str) -> str:
        found = catalog.find(provider, model)
        assert found is not None
        return found[0]

    assert key_for("a", "m") == "a/m"
    assert key_for("a", "other") == "a/*"
    assert key_for("b", "m") == "*/m"
    assert key_for("b", "other") == "*/*"
    assert _labelled(**{"a/*": 1, "*/m": 2}).find("a", "m") == (
        "a/*",
        Price(Decimal(1), Decimal(0)),
    )
    assert _labelled(**{"a/m": 1}).find("a", "x") is None


def test_override_catalogue_wins_and_leaves_original_untouched() -> None:
    base = _labelled(**{"a/m": 1, "a/n": 1})
    merged = base.merged(_labelled(**{"a/m": 9}))
    assert merged.find("a", "m") == ("a/m", Price(Decimal(9), Decimal(0)))
    assert merged.find("a", "n") == base.find("a", "n")
    assert base.find("a", "m") == ("a/m", Price(Decimal(1), Decimal(0)))
    assert (len(base), list(merged)) == (2, ["a/m", "a/n"])


def test_flat_and_nested_tables_are_equivalent() -> None:
    rates = {"input_per_mtok": 1, "output_per_mtok": 2}
    flat = PriceCatalog.from_mapping({"openai/*": rates, "openai/gpt-x": rates})
    nested = PriceCatalog.from_mapping({"openai": {"*": rates, "gpt-x": rates}})
    assert flat == nested
    assert hash(flat) == hash(nested)


def test_model_names_may_contain_slashes() -> None:
    catalog = PriceCatalog.from_mapping(
        {"router/vendor/model": {"input_per_mtok": 1, "output_per_mtok": 2}}
    )
    assert catalog.find("router", "vendor/model") is not None


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ([], "prices must be a table"),
        ({"openai": 3}, "prices.openai must be a table"),
        ({"openai/": {}}, "provider/model"),
        ({"a/m": 3}, 'prices."a/m" must be a table'),
        ({"a/m": {"input_per_mtok": 1}}, "missing 'output_per_mtok'"),
        ({"a/m": {"input_per_mtok": 1, "output_per_mtok": 1, "typo": 1}}, "unknown key 'typo'"),
        ({"a/m": {"input_per_mtok": -1, "output_per_mtok": 1}}, "must not be negative"),
        ({"a/m": {"input_per_mtok": 1, "output_per_mtok": 1, "source": 5}}, "source must be"),
        (
            {
                "a/m": {"input_per_mtok": 1, "output_per_mtok": 1},
                "a": {"m": {"input_per_mtok": 1, "output_per_mtok": 1}},
            },
            "defined twice",
        ),
    ],
)
def test_malformed_tables_name_the_offender(table: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=re.escape(message)):
        PriceCatalog.from_mapping(table)


def test_load_parses_decimals_and_dates_exactly(tmp_path: Path) -> None:
    path = tmp_path / "prices.toml"
    path.write_text(
        '[prices."a/m"]\ninput_per_mtok = 0.1\noutput_per_mtok = 0.3\nas_of = 2025-02-01\n',
        encoding="utf-8",
    )
    found = PriceCatalog.load(path).find("a", "m")
    assert found is not None
    assert found[1] == Price(Decimal("0.1"), Decimal("0.3"), as_of="2025-02-01")


def test_load_requires_a_prices_table(tmp_path: Path) -> None:
    path = tmp_path / "prices.toml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="no \\[prices\\] table"):
        PriceCatalog.load(path)


def test_sample_catalogue_is_dated_sourced_and_has_no_catch_all() -> None:
    sample = PriceCatalog.sample()
    assert 5 <= len(sample) <= 8
    assert {key.partition("/")[0] for key in sample} == {"openai", "anthropic", "google"}
    for _, price in sample.items():
        assert price.as_of == "2025-02-01"
        assert price.source is not None
        assert price.source.startswith("https://")
    assert sample.find("openai", "unknown-model") is None
