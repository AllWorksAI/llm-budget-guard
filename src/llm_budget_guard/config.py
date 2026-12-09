"""Guard configuration: TOML files, environment overrides and validation.

Environment variables, each overriding the corresponding file setting:

=====================  ====================================================
``LBG_CONFIG``         Path of the configuration file.
``LBG_DB_PATH``        Ledger database path.
``LBG_DAILY_BUDGET``   Daily budget in currency units.
``LBG_MONTHLY_BUDGET`` Monthly budget in currency units.
``LBG_TIMEZONE``       IANA timezone that defines days and months.
``LBG_CURRENCY``       Currency code.
``LBG_PRICES``         Extra TOML price file; its entries win.
=====================  ====================================================

Variables that are empty are treated as unset. Unknown keys in the file are
errors, because a misspelt budget would otherwise mean no budget at all.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_budget_guard.adapters import MAX_TOKENS_PER_CALL
from llm_budget_guard.errors import ConfigurationError
from llm_budget_guard.money import MAX_MICROS, to_micros
from llm_budget_guard.pricing import (
    PriceCatalog,
    parse_toml,
    read_toml,
    sample_prices_text,
    split_model_key,
)
from llm_budget_guard.windows import resolve_timezone

#: Ledger location used when neither the file nor the environment sets one.
DEFAULT_DB_PATH = "~/.local/state/llm-budget-guard/ledger.db"

#: Configuration file picked up from the working directory when present.
DEFAULT_CONFIG_NAME = "lbg.toml"

_MAX_TTL_SECONDS = 366 * 86_400

_EXAMPLE_HEADER = f"""\
# llm-budget-guard configuration.

[guard]
# SQLite ledger. Relative paths are resolved against this file's directory.
db_path = "{DEFAULT_DB_PATH}"
currency = "USD"
# IANA timezone that decides when a day and a month begin.
timezone = "UTC"
# Output tokens assumed when a call does not state its own maximum.
default_max_output_tokens = 1024
# true: a model without a price is an error. false: it is treated as free.
strict_pricing = true
# Budget held by a crashed process is released after this many seconds. Keep it
# longer than your slowest call.
reservation_ttl_seconds = 300

[budgets]
# Remove a line to leave that window unlimited.
daily = 5.00
monthly = 100.00

[fallbacks]
# Chains tried in order by BudgetGuard.call(task="...").
default = ["openai/gpt-4o-mini", "anthropic/claude-3-5-haiku-latest"]

"""

_GUARD_KEYS = frozenset(
    {
        "db_path",
        "currency",
        "timezone",
        "default_max_output_tokens",
        "strict_pricing",
        "reservation_ttl_seconds",
    }
)
_BUDGET_KEYS = frozenset({"daily", "monthly"})
_SECTIONS = frozenset({"guard", "budgets", "prices", "fallbacks"})


def example_toml() -> str:
    """Return the commented example configuration written by ``lbg init``."""
    return _EXAMPLE_HEADER + sample_prices_text()


def _expand(value: object, name: str) -> Path:
    """Validate a path setting and expand ``~``."""
    if not isinstance(value, str | Path) or not str(value).strip() or "\0" in str(value):
        raise ConfigurationError(f"{name} must be a non-empty path")
    try:
        return Path(value).expanduser()
    except RuntimeError:
        raise ConfigurationError(f"{name}: cannot expand '~', no home directory") from None


def _positive_int(value: object, name: str, maximum: int) -> None:
    """Require an ``int`` in ``1..maximum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer, got {type(value).__name__}")
    if not 1 <= value <= maximum:
        raise ConfigurationError(f"{name} must be between 1 and {maximum}, got {value}")


def _budget(value: object, name: str) -> int:
    """Parse a budget given in currency units."""
    try:
        return to_micros(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name}: {exc}") from None


def _table(data: Mapping[str, Any], name: str, origin: str) -> Mapping[str, Any]:
    """Return a section that must be a table; absent means empty."""
    section = data.get(name, {})
    if not isinstance(section, Mapping):
        raise ConfigurationError(f"{origin}: {name} must be a table")
    return section


def _reject_unknown(table: Mapping[str, Any], known: frozenset[str], where: str) -> None:
    """Raise when a table holds a key this version does not understand."""
    for key in table:
        if key not in known:
            expected = ", ".join(sorted(known))
            raise ConfigurationError(f"{where}: unknown key {key!r} (expected one of: {expected})")


def check_db_path(path: Path) -> None:
    """Check that a ledger could be opened at ``path``, without creating anything.

    Raises:
        ConfigurationError: If the path is a directory, is not readable and
            writable, or lies below something that cannot hold directories.
    """
    try:
        if path.is_dir():
            raise ConfigurationError(f"db_path: {path} is a directory, expected a file")
        if path.exists():
            if not os.access(path, os.R_OK | os.W_OK):
                raise ConfigurationError(f"db_path: {path} is not readable and writable")
            return
        ancestor = path.absolute().parent
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            raise ConfigurationError(
                f"db_path: cannot create {path.parent}: {ancestor} is not a writable directory"
            )
    except OSError as exc:
        raise ConfigurationError(f"db_path: cannot access {path}: {exc.strerror}") from None


@dataclass(frozen=True)
class GuardConfig:
    """Validated, immutable configuration of a :class:`BudgetGuard`.

    Build one directly, or use :meth:`load` for files and environment.

    Attributes:
        db_path: Ledger database; ``~`` is expanded.
        currency: Currency code of every amount. Display only, never converted.
        timezone: IANA timezone that defines days and months.
        default_max_output_tokens: Output tokens assumed by estimates when the
            caller gives no maximum.
        strict_pricing: Whether an unknown model price is an error. When
            ``False`` such calls are booked at zero cost and escape the budget.
        reservation_ttl_seconds: Lifetime of a reservation that is never settled.
        daily_budget_micros: Daily limit in micros, ``None`` for unlimited.
        monthly_budget_micros: Monthly limit in micros, ``None`` for unlimited.
        prices: Active price catalogue.
        fallbacks: Candidate chains by task, each entry ``"provider/model"``.
    """

    db_path: Path = Path(DEFAULT_DB_PATH)
    currency: str = "USD"
    timezone: str = "UTC"
    default_max_output_tokens: int = 1024
    strict_pricing: bool = True
    reservation_ttl_seconds: int = 300
    daily_budget_micros: int | None = None
    monthly_budget_micros: int | None = None
    prices: PriceCatalog = field(default_factory=PriceCatalog)
    fallbacks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate every field, raising ``ConfigurationError`` by name."""
        object.__setattr__(self, "db_path", _expand(self.db_path, "db_path"))
        if not isinstance(self.currency, str) or not self.currency.isalnum():
            raise ConfigurationError(f"currency must be a code such as 'USD': {self.currency!r}")
        resolve_timezone(self.timezone)
        _positive_int(
            self.default_max_output_tokens, "default_max_output_tokens", MAX_TOKENS_PER_CALL
        )
        _positive_int(self.reservation_ttl_seconds, "reservation_ttl_seconds", _MAX_TTL_SECONDS)
        if not isinstance(self.strict_pricing, bool):
            raise ConfigurationError("strict_pricing must be true or false")
        for name in ("daily_budget_micros", "monthly_budget_micros"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigurationError(f"{name} must be an integer number of micros")
            if not 0 <= value <= MAX_MICROS:
                raise ConfigurationError(f"{name} must not be negative or exceed {MAX_MICROS}")
        if not isinstance(self.prices, PriceCatalog):
            raise ConfigurationError("prices must be a PriceCatalog")
        chains: dict[str, tuple[str, ...]] = {}
        for task, chain in self.fallbacks.items():
            if not isinstance(chain, list | tuple) or not chain:
                raise ConfigurationError(f"fallbacks.{task} must be a non-empty list of models")
            for entry in chain:
                split_model_key(entry, f"fallbacks.{task} entry")
            chains[task] = tuple(chain)
        object.__setattr__(self, "fallbacks", chains)

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
        *,
        origin: str = "config",
        base_dir: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> GuardConfig:
        """Build a configuration from parsed TOML data.

        Args:
            data: Mapping with the sections ``guard``, ``budgets``, ``prices``
                and ``fallbacks``, all optional.
            origin: File name or label used to prefix error messages.
            base_dir: Directory against which a relative ``db_path`` is resolved.
            env: Environment overrides; none are applied when omitted.

        Raises:
            ConfigurationError: If any setting is invalid.
        """
        env = {} if env is None else env
        _reject_unknown(data, _SECTIONS, origin)
        guard = dict(_table(data, "guard", origin))
        budgets = _table(data, "budgets", origin)
        _reject_unknown(guard, _GUARD_KEYS, f"{origin}: [guard]")
        _reject_unknown(budgets, _BUDGET_KEYS, f"{origin}: [budgets]")

        limits: dict[str, int | None] = {"daily": None, "monthly": None}
        for window, variable in (("daily", "LBG_DAILY_BUDGET"), ("monthly", "LBG_MONTHLY_BUDGET")):
            if env.get(variable):
                limits[window] = _budget(env[variable], variable)
            elif window in budgets:
                limits[window] = _budget(budgets[window], f"{origin}: budgets.{window}")

        prices = PriceCatalog.from_mapping(_table(data, "prices", origin), origin=origin)
        if env.get("LBG_PRICES"):
            extra = _expand(env["LBG_PRICES"], "LBG_PRICES")
            prices = prices.merged(PriceCatalog.load(extra))

        if "db_path" in guard and base_dir is not None:
            guard["db_path"] = base_dir / _expand(guard["db_path"], f"{origin}: guard.db_path")
        for key, variable in (
            ("db_path", "LBG_DB_PATH"),
            ("timezone", "LBG_TIMEZONE"),
            ("currency", "LBG_CURRENCY"),
        ):
            if env.get(variable):
                guard[key] = env[variable]
        try:
            return cls(
                **guard,
                daily_budget_micros=limits["daily"],
                monthly_budget_micros=limits["monthly"],
                prices=prices,
                fallbacks=_table(data, "fallbacks", origin),
            )
        except ConfigurationError as exc:
            raise ConfigurationError(f"{origin}: {exc}") from None

    @classmethod
    def load(
        cls, path: str | Path | None = None, env: Mapping[str, str] | None = None
    ) -> GuardConfig:
        """Load the configuration file and apply environment overrides.

        The file is ``path``, else ``LBG_CONFIG``, else ``lbg.toml`` in the
        working directory if it exists. Without any file the built-in defaults
        apply: no budgets and no prices.

        Args:
            path: Explicit configuration file.
            env: Environment to read, ``os.environ`` by default.

        Raises:
            ConfigurationError: If the file is missing, unreadable or invalid,
                or the ledger path cannot be used.
        """
        env = os.environ if env is None else env
        source: Path | None = None
        if path is not None:
            source = _expand(path, "config path")
        elif env.get("LBG_CONFIG"):
            source = _expand(env["LBG_CONFIG"], "LBG_CONFIG")
        elif Path(DEFAULT_CONFIG_NAME).is_file():
            source = Path(DEFAULT_CONFIG_NAME)
        if source is None:
            config = cls.from_mapping({}, origin="environment", env=env)
        else:
            config = cls.from_mapping(
                read_toml(source),
                origin=str(source),
                base_dir=source.absolute().parent,
                env=env,
            )
        check_db_path(config.db_path)
        return config

    @classmethod
    def example(cls) -> GuardConfig:
        """Return the configuration that ``lbg init`` writes, fully populated."""
        return cls.from_mapping(parse_toml(example_toml(), "example"), origin="example")
