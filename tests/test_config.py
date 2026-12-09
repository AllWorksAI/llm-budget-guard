"""Configuration loading and validation."""

from __future__ import annotations

import os
import pickle
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from helpers import dollars
from llm_budget_guard import BudgetGuard, ConfigurationError, GuardConfig, PriceCatalog

FULL = """
[guard]
db_path = "state/ledger.db"
currency = "EUR"
timezone = "UTC"
default_max_output_tokens = 256
strict_pricing = false
reservation_ttl_seconds = 60

[budgets]
daily = 0.1
monthly = 2

[prices."acme/large"]
input_per_mtok = 0.15
output_per_mtok = 0.60

[fallbacks]
chat = ["acme/large", "acme/small"]
"""


def write(directory: Path, text: str, name: str = "lbg.toml") -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_load_full_file(tmp_path: Path) -> None:
    config = GuardConfig.load(write(tmp_path, FULL), env={})
    assert config.db_path == tmp_path / "state" / "ledger.db"
    assert (config.currency, config.timezone) == ("EUR", "UTC")
    assert config.default_max_output_tokens == 256
    assert config.strict_pricing is False
    assert config.reservation_ttl_seconds == 60
    assert config.daily_budget_micros == 100_000
    assert config.monthly_budget_micros == 2_000_000
    assert config.fallbacks == {"chat": ("acme/large", "acme/small")}
    found = config.prices.find("acme", "large")
    assert found is not None
    assert found[1].input_per_mtok == Decimal("0.15")


def test_loading_creates_nothing_on_disk(tmp_path: Path) -> None:
    GuardConfig.load(write(tmp_path, FULL), env={})
    assert not (tmp_path / "state").exists()


def test_defaults_without_any_file(tmp_path: Path) -> None:
    config = GuardConfig.load(env={})
    assert config.daily_budget_micros is None
    assert config.monthly_budget_micros is None
    assert config.strict_pricing is True
    assert config.reservation_ttl_seconds == 300
    assert config.db_path == Path("~/.local/state/llm-budget-guard/ledger.db").expanduser()


def test_file_discovery_order(tmp_path: Path) -> None:
    write(tmp_path, '[guard]\ncurrency = "AAA"\n')
    from_env = write(tmp_path, '[guard]\ncurrency = "BBB"\n', "env.toml")
    explicit = write(tmp_path, '[guard]\ncurrency = "CCC"\n', "explicit.toml")
    env = {"LBG_CONFIG": str(from_env)}
    assert GuardConfig.load(env={}).currency == "AAA"
    assert GuardConfig.load(env=env).currency == "BBB"
    assert GuardConfig.load(explicit, env=env).currency == "CCC"


def test_environment_overrides_file(tmp_path: Path) -> None:
    prices = write(
        tmp_path,
        '[prices."acme/large"]\ninput_per_mtok = 9\noutput_per_mtok = 9\n',
        "prices.toml",
    )
    env = {
        "LBG_DB_PATH": str(tmp_path / "other.db"),
        "LBG_DAILY_BUDGET": "7.5",
        "LBG_MONTHLY_BUDGET": "",
        "LBG_CURRENCY": "GBP",
        "LBG_TIMEZONE": "UTC",
        "LBG_PRICES": str(prices),
    }
    config = GuardConfig.load(write(tmp_path, FULL), env=env)
    assert config.db_path == tmp_path / "other.db"
    assert config.daily_budget_micros == dollars("7.5")
    assert config.monthly_budget_micros == dollars("2"), "an empty variable counts as unset"
    assert config.currency == "GBP"
    found = config.prices.find("acme", "large")
    assert found is not None
    assert found[1].input_per_mtok == 9


def test_environment_defaults_to_the_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LBG_DAILY_BUDGET", "3")
    monkeypatch.setenv("LBG_DB_PATH", str(tmp_path / "x.db"))
    with BudgetGuard.from_toml() as guard:
        assert guard.config.daily_budget_micros == dollars("3")


def test_home_is_expanded() -> None:
    config = GuardConfig.load(env={"LBG_DB_PATH": "~/ledger.db"})
    assert config.db_path == Path.home() / "ledger.db"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[guard\n", "invalid TOML"),
        ("[unknown]\n", "unknown key 'unknown'"),
        ("[guard]\ndbpath = 'x'\n", "[guard]: unknown key 'dbpath'"),
        ("[budgets]\ndayly = 5\n", "[budgets]: unknown key 'dayly'"),
        ("budgets = 5\n", "budgets must be a table"),
        ("[budgets]\ndaily = -1\n", "budgets.daily: monetary value must not be negative"),
        ("[budgets]\nmonthly = nan\n", "budgets.monthly: monetary value must be finite"),
        ("[budgets]\ndaily = true\n", "budgets.daily"),
        ("[budgets]\ndaily = []\n", "budgets.daily"),
        ("[guard]\ntimezone = 'Mars/Olympus'\n", "unknown timezone: 'Mars/Olympus'"),
        ("[guard]\ndefault_max_output_tokens = 0\n", "default_max_output_tokens"),
        ("[guard]\ndefault_max_output_tokens = 1.5\n", "default_max_output_tokens"),
        ("[guard]\nreservation_ttl_seconds = 0\n", "reservation_ttl_seconds"),
        ("[guard]\nreservation_ttl_seconds = true\n", "reservation_ttl_seconds"),
        ("[guard]\nstrict_pricing = 'no'\n", "strict_pricing"),
        ("[guard]\ncurrency = ''\n", "currency"),
        ("[guard]\ndb_path = ''\n", "db_path"),
        ("[guard]\ndb_path = 3\n", "db_path"),
        ("[fallbacks]\nchat = []\n", "fallbacks.chat"),
        ("[fallbacks]\nchat = 'acme/large'\n", "fallbacks.chat"),
        ("[fallbacks]\nchat = ['']\n", "fallbacks.chat entry"),
        ("[fallbacks]\nchat = ['large']\n", "fallbacks.chat entry"),
        ('[prices."a/m"]\ninput_per_mtok = 1\n', "missing 'output_per_mtok'"),
    ],
)
def test_invalid_files_name_file_and_key(tmp_path: Path, text: str, message: str) -> None:
    path = write(tmp_path, text)
    with pytest.raises(ConfigurationError, match=re.escape(message)) as caught:
        GuardConfig.load(path, env={})
    assert str(path) in str(caught.value)
    assert "\n" not in str(caught.value)


@pytest.mark.parametrize(
    "text", ["x = " + "[" * 100_000, "x = " + "9" * 10_000, "x = 1e99999999999999999999999"]
)
def test_pathological_toml_is_a_configuration_error(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigurationError):
        GuardConfig.load(write(tmp_path, text), env={})


def test_missing_binary_and_directory_config_files(tmp_path: Path) -> None:
    binary = tmp_path / "binary.toml"
    binary.write_bytes(b"\xff\xfe\x00")
    for path in (tmp_path / "missing.toml", binary, tmp_path):
        with pytest.raises(ConfigurationError, match=re.escape(str(path))):
            GuardConfig.load(path, env={})


@pytest.mark.parametrize("variable", ["LBG_DAILY_BUDGET", "LBG_MONTHLY_BUDGET"])
def test_invalid_environment_budget_names_the_variable(variable: str) -> None:
    for value in ("-1", "lots"):
        with pytest.raises(ConfigurationError, match=variable):
            GuardConfig.load(env={variable: value})


def test_db_path_that_is_a_directory(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"db_path: .* is a directory"):
        GuardConfig.load(env={"LBG_DB_PATH": str(tmp_path)})


def test_db_path_below_a_regular_file(tmp_path: Path) -> None:
    blocker = write(tmp_path, "", "blocker")
    path = blocker / "sub" / "ledger.db"
    with pytest.raises(ConfigurationError, match="db_path"):
        GuardConfig.load(env={"LBG_DB_PATH": str(path)})
    with pytest.raises(ConfigurationError, match="db_path"):
        BudgetGuard(GuardConfig(db_path=path))


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and an unprivileged user",
)
def test_unreadable_files_and_unwritable_parents(tmp_path: Path) -> None:
    secret = write(tmp_path, "", "secret.toml")
    secret.chmod(0)
    with pytest.raises(ConfigurationError, match=r"cannot read .*secret\.toml"):
        GuardConfig.load(secret, env={})
    with pytest.raises(ConfigurationError, match="not readable and writable"):
        GuardConfig.load(env={"LBG_DB_PATH": str(secret)})
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    with pytest.raises(ConfigurationError, match="not a writable directory"):
        GuardConfig.load(env={"LBG_DB_PATH": str(locked / "sub" / "ledger.db")})


def test_direct_construction_is_validated_and_immutable() -> None:
    with pytest.raises(ConfigurationError, match="daily_budget_micros"):
        GuardConfig(daily_budget_micros=-1)
    with pytest.raises(ConfigurationError, match="monthly_budget_micros"):
        GuardConfig(monthly_budget_micros=1.5)  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        GuardConfig().currency = "EUR"  # type: ignore[misc]


def test_example_is_fully_populated_and_picklable() -> None:
    example = GuardConfig.example()
    assert example.daily_budget_micros == dollars("5")
    assert example.monthly_budget_micros == dollars("100")
    assert example.prices == PriceCatalog.sample()
    for entry in example.fallbacks["default"]:
        assert example.prices.find(*entry.split("/")) is not None
    assert pickle.loads(pickle.dumps(example)) == example
