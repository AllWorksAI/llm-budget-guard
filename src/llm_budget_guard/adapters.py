"""Token usage extraction from provider responses.

Providers disagree about what "input tokens" means, so every extractor
normalises to the same triple, held by :class:`Usage`:

``input_tokens``
    **Non-cached** input tokens, billed at the regular input rate.
``output_tokens``
    Generated tokens, billed at the output rate.
``cached_input_tokens``
    Input tokens served from a prompt cache, billed at the cached rate.

How each provider reports them:

* **OpenAI** reports *total* input. ``prompt_tokens`` (Chat Completions) and
  ``input_tokens`` (Responses API) include the cached tokens, so the cached
  subset is subtracted.
* **Anthropic** reports *uncached* input. ``input_tokens`` already excludes
  cache reads. Cache creation tokens are counted as regular input; providers may
  bill them at a premium, which this normalisation does not model.
* **Gemini** reports *total* input. ``promptTokenCount`` includes
  ``cachedContentTokenCount``. Reasoning tokens (``thoughtsTokenCount``) are
  reported separately from the candidates and are added to the output.

All extractors accept the parsed JSON mapping or an SDK object exposing the
same names as attributes. They raise :class:`~llm_budget_guard.errors.UsageError`
rather than guess: a missing or malformed count is never read as zero.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from llm_budget_guard.errors import UsageError

#: Sanity limit per call and token kind; larger counts are treated as malformed.
MAX_TOKENS_PER_CALL: int = 1_000_000_000


def check_token_count(name: str, value: object) -> int:
    """Validate one token count.

    Args:
        name: Name used in the error message.
        value: The candidate count.

    Returns:
        ``value`` unchanged, typed as ``int``.

    Raises:
        UsageError: If ``value`` is not an ``int`` (``bool`` is rejected too),
            is negative, or exceeds :data:`MAX_TOKENS_PER_CALL`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise UsageError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise UsageError(f"{name} must not be negative, got {value}")
    if value > MAX_TOKENS_PER_CALL:
        raise UsageError(f"{name} is implausibly large (limit {MAX_TOKENS_PER_CALL})")
    return value


@dataclass(frozen=True)
class Usage:
    """Normalised token usage of one call.

    Attributes:
        input_tokens: Non-cached input tokens.
        output_tokens: Generated tokens.
        cached_input_tokens: Input tokens read from a prompt cache.
    """

    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        """Reject anything but non-negative integers with ``UsageError``."""
        check_token_count("input_tokens", self.input_tokens)
        check_token_count("output_tokens", self.output_tokens)
        check_token_count("cached_input_tokens", self.cached_input_tokens)

    @property
    def total_tokens(self) -> int:
        """Sum of non-cached input, cached input and output tokens."""
        return self.input_tokens + self.cached_input_tokens + self.output_tokens


def _get(source: Any, *names: str) -> Any:
    """Return the first non-``None`` key or attribute among ``names``."""
    for name in names:
        value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
        if value is not None:
            return value
    return None


def _required(source: Any, shape: str, *names: str) -> int:
    """Return a mandatory token count, or raise naming the missing field."""
    value = _get(source, *names)
    if value is None:
        raise UsageError(f"{shape} usage is missing {names[0]!r}")
    return check_token_count(names[0], value)


def _optional(source: Any, *names: str) -> int:
    """Return an optional token count; absent or null means zero."""
    value = _get(source, *names)
    return 0 if value is None else check_token_count(names[0], value)


def _section(payload: Any, shape: str, *names: str) -> Any:
    """Return the usage section of a response, or raise when there is none."""
    section = _get(payload, *names)
    if section is None:
        raise UsageError(f"{shape} response carries no {names[0]!r} section")
    return section


def _split_cached(total: int, cached: int, shape: str) -> int:
    """Subtract the cached subset from a total input count."""
    if cached > total:
        raise UsageError(
            f"{shape} usage reports more cached tokens ({cached}) than input ({total})"
        )
    return total - cached


def openai_usage(payload: Any) -> Usage:
    """Extract usage from an OpenAI-style response.

    Reads ``usage.prompt_tokens``, ``usage.completion_tokens`` and
    ``usage.prompt_tokens_details.cached_tokens``. The Responses API spelling
    (``input_tokens``, ``output_tokens``, ``input_tokens_details``) is accepted
    as well.

    Raises:
        UsageError: If usage is absent or malformed.
    """
    usage = _section(payload, "OpenAI", "usage")
    if _get(usage, "prompt_tokens") is None and _get(usage, "input_tokens") is not None:
        total = _required(usage, "OpenAI", "input_tokens")
        output = _required(usage, "OpenAI", "output_tokens")
        details = _get(usage, "input_tokens_details")
    else:
        total = _required(usage, "OpenAI", "prompt_tokens")
        output = _required(usage, "OpenAI", "completion_tokens")
        details = _get(usage, "prompt_tokens_details")
    cached = 0 if details is None else _optional(details, "cached_tokens")
    return Usage(_split_cached(total, cached, "OpenAI"), output, cached)


def anthropic_usage(payload: Any) -> Usage:
    """Extract usage from an Anthropic-style response.

    Reads ``usage.input_tokens``, ``output_tokens``, ``cache_read_input_tokens``
    and ``cache_creation_input_tokens``; creation tokens count as regular input.

    Raises:
        UsageError: If usage is absent or malformed.
    """
    usage = _section(payload, "Anthropic", "usage")
    fresh = _required(usage, "Anthropic", "input_tokens")
    created = _optional(usage, "cache_creation_input_tokens")
    return Usage(
        input_tokens=fresh + created,
        output_tokens=_required(usage, "Anthropic", "output_tokens"),
        cached_input_tokens=_optional(usage, "cache_read_input_tokens"),
    )


def gemini_usage(payload: Any) -> Usage:
    """Extract usage from a Gemini-style response.

    Reads ``usageMetadata.promptTokenCount``, ``candidatesTokenCount``,
    ``cachedContentTokenCount`` and, when present, ``thoughtsTokenCount``. The
    snake_case names used by SDK objects are accepted as well.

    Raises:
        UsageError: If usage is absent or malformed.
    """
    usage = _section(payload, "Gemini", "usageMetadata", "usage_metadata")
    total = _required(usage, "Gemini", "promptTokenCount", "prompt_token_count")
    output = _required(usage, "Gemini", "candidatesTokenCount", "candidates_token_count")
    thoughts = _optional(usage, "thoughtsTokenCount", "thoughts_token_count")
    cached = _optional(usage, "cachedContentTokenCount", "cached_content_token_count")
    return Usage(_split_cached(total, cached, "Gemini"), output + thoughts, cached)


def auto_usage(payload: Any) -> Usage:
    """Detect the response shape and extract its usage.

    Shapes are tried in the order OpenAI, Anthropic, Gemini. Once a shape is
    recognised its extractor decides, so a malformed payload reports the
    specific problem.

    Raises:
        UsageError: If no shape matches, or the matching one is malformed.
    """
    usage = _get(payload, "usage")
    if usage is not None:
        if _get(usage, "prompt_tokens", "input_tokens_details") is not None:
            return openai_usage(payload)
        if _get(usage, "input_tokens") is not None:
            return anthropic_usage(payload)
    if _get(payload, "usageMetadata", "usage_metadata") is not None:
        return gemini_usage(payload)
    raise UsageError(
        "no token usage found in the response; tried the shapes "
        "openai (usage.prompt_tokens), anthropic (usage.input_tokens) and "
        "gemini (usageMetadata.promptTokenCount)"
    )


def explicit_usage(*, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> Usage:
    """Build a :class:`Usage` for clients that report usage their own way.

    ``input_tokens`` must exclude the cached subset, as everywhere else in this
    library.

    Raises:
        UsageError: If a count is not a non-negative integer.
    """
    return Usage(input_tokens, output_tokens, cached_input_tokens)


#: Extractors selectable by name in ``BudgetGuard.call(extract=...)``.
EXTRACTORS: dict[str, Callable[[Any], Usage]] = {
    "auto": auto_usage,
    "openai": openai_usage,
    "anthropic": anthropic_usage,
    "gemini": gemini_usage,
}
