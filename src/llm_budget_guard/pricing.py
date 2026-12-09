"""Price catalogue and cost calculation.

Prices are ``Decimal`` amounts per **million tokens**. One currency unit is a
million micros, so a price per million tokens is numerically equal to a price in
micros per token, and the cost of a call in micros is simply
``tokens * price_per_mtok``.

Fractions of a micro are rounded **up**, once per call: a budget guard may
overstate a call by less than one micro but never understates it.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_CEILING, Decimal, InvalidOperation, localcontext
from importlib import resources
from pathlib import Path
from typing import Any

from llm_budget_guard.adapters import Usage
from llm_budget_guard.errors import ConfigurationError

_MAX_PRICE_PER_MTOK = Decimal(1_000_000)
_PRICE_KEYS = frozenset(
    {"input_per_mtok", "output_per_mtok", "cached_input_per_mtok", "as_of", "source"}
)


def _price_decimal(name: str, value: object) -> Decimal:
    """Convert one rate to ``Decimal``, rejecting anything not a sane price."""
    if isinstance(value, bool) or not isinstance(value, str | int | float | Decimal):
        raise ConfigurationError(f"{name} must be a number, got {type(value).__name__}")
    try:
        rate = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation:
        raise ConfigurationError(f"{name} is not a valid number: {value!r}") from None
    if not rate.is_finite():
        raise ConfigurationError(f"{name} must be finite, got {value!r}")
    if rate < 0:
        raise ConfigurationError(f"{name} must not be negative, got {value!r}")
    if rate > _MAX_PRICE_PER_MTOK:
        raise ConfigurationError(f"{name} is implausibly large (limit {_MAX_PRICE_PER_MTOK})")
    return rate


@dataclass(frozen=True)
class Price:
    """Rates of one model, per million tokens.

    Numeric strings, ints and floats are converted to ``Decimal`` on creation.

    Attributes:
        input_per_mtok: Rate for non-cached input tokens.
        output_per_mtok: Rate for output tokens.
        cached_input_per_mtok: Rate for cached input tokens. ``None`` bills them
            at the regular input rate; an explicit zero makes them free.
        as_of: When the rate was last checked, as free text or ISO date.
        source: Where the rate came from, typically a URL.
    """

    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cached_input_per_mtok: Decimal | None = None
    as_of: str | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        """Normalise and validate the rates."""
        for name in ("input_per_mtok", "output_per_mtok", "cached_input_per_mtok"):
            value = getattr(self, name)
            if value is None and name == "cached_input_per_mtok":
                continue
            object.__setattr__(self, name, _price_decimal(name, value))

    def cost_micros(self, usage: Usage) -> int:
        """Return the cost of ``usage`` in micros, rounded up to a whole micro."""
        cached_rate = self.cached_input_per_mtok
        if cached_rate is None:
            cached_rate = self.input_per_mtok
        with localcontext() as ctx:
            ctx.prec = 60
            total = (
                usage.input_tokens * self.input_per_mtok
                + usage.output_tokens * self.output_per_mtok
                + usage.cached_input_tokens * cached_rate
            )
            return int(total.to_integral_value(rounding=ROUND_CEILING))


def split_model_key(key: object, what: str = "model") -> tuple[str, str]:
    """Split ``"provider/model"`` at the first slash.

    Args:
        key: The combined name. The model part may itself contain slashes.
        what: How to describe the value in the error message.

    Raises:
        ConfigurationError: If either part is missing.
    """
    if isinstance(key, str):
        provider, separator, model = key.partition("/")
        if separator and provider.strip() and model.strip():
            return provider, model
    raise ConfigurationError(f"{what} must look like 'provider/model', got {key!r}")


def _price_from_table(key: str, table: object, origin: str) -> Price:
    """Build one :class:`Price` from its TOML table."""
    where = f'{origin}: prices."{key}"'
    if not isinstance(table, Mapping):
        raise ConfigurationError(f"{where} must be a table")
    unknown = sorted(str(name) for name in table if name not in _PRICE_KEYS)
    if unknown:
        raise ConfigurationError(
            f"{where} has unknown key {unknown[0]!r} (quote model names that contain dots)"
        )
    for name in ("input_per_mtok", "output_per_mtok"):
        if name not in table:
            raise ConfigurationError(f"{where} is missing {name!r}")
    labels: dict[str, str | None] = {}
    for name in ("as_of", "source"):
        value = table.get(name)
        if isinstance(value, date):
            value = value.isoformat()
        if value is not None and not isinstance(value, str):
            raise ConfigurationError(f"{where}.{name} must be a string")
        labels[name] = value
    try:
        return Price(
            table["input_per_mtok"],
            table["output_per_mtok"],
            table.get("cached_input_per_mtok"),
            as_of=labels["as_of"],
            source=labels["source"],
        )
    except ConfigurationError as exc:
        raise ConfigurationError(f"{where}: {exc}") from None


class PriceCatalog:
    """Immutable mapping from ``"provider/model"`` to :class:`Price`.

    Either part of a key may be the wildcard ``*``. Lookups try the exact key
    first, then ``provider/*``, then ``*/model``, then ``*/*``.
    """

    def __init__(self, prices: Mapping[str, Price] | None = None) -> None:
        """Copy ``prices`` after validating its keys."""
        self._prices: dict[str, Price] = {}
        for key, price in (prices or {}).items():
            split_model_key(key, "price key")
            if not isinstance(price, Price):
                raise ConfigurationError(f"price for {key!r} must be a Price")
            self._prices[key] = price

    @classmethod
    def from_mapping(cls, data: object, *, origin: str = "prices") -> PriceCatalog:
        """Build a catalogue from the contents of a ``[prices]`` table.

        Entries are either flat (``{"openai/gpt-4o": {...}}``) or nested by
        provider (``{"openai": {"gpt-4o": {...}, "*": {...}}}``).

        Args:
            data: The parsed table.
            origin: File name or label used to prefix error messages.

        Raises:
            ConfigurationError: If an entry is malformed or defined twice.
        """
        if not isinstance(data, Mapping):
            raise ConfigurationError(f"{origin}: prices must be a table")
        flat: list[tuple[str, object]] = []
        for key, value in data.items():
            if "/" in str(key):
                flat.append((str(key), value))
            elif isinstance(value, Mapping):
                flat.extend((f"{key}/{model}", table) for model, table in value.items())
            else:
                raise ConfigurationError(f"{origin}: prices.{key} must be a table")
        prices: dict[str, Price] = {}
        for key, table in flat:
            split_model_key(key, f"{origin}: price key")
            if key in prices:
                raise ConfigurationError(f'{origin}: prices."{key}" is defined twice')
            prices[key] = _price_from_table(key, table, origin)
        return cls(prices)

    @classmethod
    def load(cls, path: str | Path) -> PriceCatalog:
        """Load a TOML file holding a ``[prices]`` table (other tables are ignored).

        Raises:
            ConfigurationError: If the file cannot be read or is malformed.
        """
        data = read_toml(Path(path))
        if "prices" not in data:
            raise ConfigurationError(f"{path}: no [prices] table found")
        return cls.from_mapping(data["prices"], origin=str(path))

    @classmethod
    def sample(cls) -> PriceCatalog:
        """Return the bundled illustrative catalogue.

        The rates are dated examples. Check them against your provider before
        relying on them.
        """
        data = parse_toml(sample_prices_text(), "sample_prices.toml")
        return cls.from_mapping(data["prices"], origin="sample_prices.toml")

    def find(self, provider: str, model: str) -> tuple[str, Price] | None:
        """Return the matching ``(key, price)``, or ``None`` when nothing matches."""
        for key in (f"{provider}/{model}", f"{provider}/*", f"*/{model}", "*/*"):
            price = self._prices.get(key)
            if price is not None:
                return key, price
        return None

    def merged(self, override: PriceCatalog) -> PriceCatalog:
        """Return a new catalogue where entries of ``override`` win."""
        return PriceCatalog({**self._prices, **override._prices})

    def items(self) -> list[tuple[str, Price]]:
        """Return all ``(key, price)`` pairs sorted by key."""
        return sorted(self._prices.items())

    def __iter__(self) -> Iterator[str]:
        """Iterate over the keys in sorted order."""
        return iter(sorted(self._prices))

    def __len__(self) -> int:
        """Return the number of entries."""
        return len(self._prices)

    def __eq__(self, other: object) -> bool:
        """Compare two catalogues by content."""
        return self._prices == other._prices if isinstance(other, PriceCatalog) else NotImplemented

    def __hash__(self) -> int:
        """Hash consistently with equality."""
        return hash(frozenset(self._prices))

    def __repr__(self) -> str:
        """Summarise the catalogue without listing every entry."""
        return f"PriceCatalog({len(self._prices)} entries)"


def sample_prices_text() -> str:
    """Return the raw text of the bundled ``sample_prices.toml``."""
    data = resources.files("llm_budget_guard") / "data" / "sample_prices.toml"
    return data.read_text(encoding="utf-8")


def parse_toml(text: str, origin: str) -> dict[str, Any]:
    """Parse TOML with exact decimals, naming ``origin`` in any error."""
    try:
        return tomllib.loads(text, parse_float=Decimal)
    except (ValueError, InvalidOperation, RecursionError) as exc:
        detail = str(exc) if isinstance(exc, tomllib.TOMLDecodeError) else "unsupported value"
        raise ConfigurationError(f"{origin}: invalid TOML: {detail}") from None


def read_toml(path: Path) -> dict[str, Any]:
    """Read and parse a TOML file, turning every failure into ``ConfigurationError``."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ConfigurationError(f"{path}: not a UTF-8 text file") from None
    except (OSError, ValueError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) else str(exc)
        raise ConfigurationError(f"cannot read {path}: {reason}") from None
    return parse_toml(text, str(path))
