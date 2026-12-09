"""Usage extraction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from llm_budget_guard import (
    Usage,
    UsageError,
    anthropic_usage,
    auto_usage,
    explicit_usage,
    gemini_usage,
    openai_usage,
)

OPENAI = {
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 40},
    }
}
OPENAI_RESPONSES = {
    "usage": {
        "input_tokens": 100,
        "output_tokens": 20,
        "input_tokens_details": {"cached_tokens": 40},
    }
}
ANTHROPIC = {
    "usage": {
        "input_tokens": 50,
        "output_tokens": 20,
        "cache_creation_input_tokens": 10,
        "cache_read_input_tokens": 40,
    }
}
GEMINI = {
    "usageMetadata": {
        "promptTokenCount": 100,
        "candidatesTokenCount": 15,
        "thoughtsTokenCount": 5,
        "cachedContentTokenCount": 40,
    }
}


def to_object(value: Any) -> Any:
    """Turn nested dicts into attribute objects, like an SDK response."""
    if isinstance(value, dict):
        return SimpleNamespace(**{key: to_object(item) for key, item in value.items()})
    return value


@pytest.mark.parametrize("convert", [lambda payload: payload, to_object], ids=["dict", "object"])
@pytest.mark.parametrize(
    ("extract", "payload"),
    [
        (openai_usage, OPENAI),
        (openai_usage, OPENAI_RESPONSES),
        (anthropic_usage, ANTHROPIC),
        (gemini_usage, GEMINI),
        (auto_usage, OPENAI),
        (auto_usage, OPENAI_RESPONSES),
        (auto_usage, ANTHROPIC),
        (auto_usage, GEMINI),
    ],
)
def test_providers_normalise_to_the_same_usage(extract: Any, payload: Any, convert: Any) -> None:
    assert extract(convert(payload)) == Usage(60, 20, 40)


def test_gemini_snake_case_sdk_object() -> None:
    payload = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=3, cached_content_token_count=None
        )
    )
    assert auto_usage(payload) == Usage(10, 3, 0)


def test_optional_fields_may_be_absent_or_null() -> None:
    assert openai_usage({"usage": {"prompt_tokens": 5, "completion_tokens": 1}}) == Usage(5, 1)
    payload = {"usage": {"input_tokens": 5, "output_tokens": 1, "cache_read_input_tokens": None}}
    assert anthropic_usage(payload) == Usage(5, 1)


@pytest.mark.parametrize("payload", [{}, None, "text", {"usage": None}, {"usage": {}}, {"id": 1}])
def test_auto_lists_the_shapes_it_tried(payload: Any) -> None:
    with pytest.raises(UsageError, match=r"openai .* anthropic .* gemini"):
        auto_usage(payload)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"usage": {"prompt_tokens": 5}}, "missing 'completion_tokens'"),
        ({"usage": {"prompt_tokens": -5, "completion_tokens": 1}}, "must not be negative"),
        ({"usage": {"prompt_tokens": "5", "completion_tokens": 1}}, "must be an integer"),
        ({"usage": {"prompt_tokens": True, "completion_tokens": 1}}, "got bool"),
        ({"usage": {"prompt_tokens": 10**12, "completion_tokens": 1}}, "implausibly large"),
        (
            {
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 6},
                }
            },
            "more cached tokens",
        ),
        ({"usage": {"input_tokens": 5}}, "missing 'output_tokens'"),
        ({"usageMetadata": {"promptTokenCount": 5}}, "missing 'candidatesTokenCount'"),
    ],
)
def test_malformed_payloads_are_rejected(payload: Any, message: str) -> None:
    with pytest.raises(UsageError, match=message):
        auto_usage(payload)


@pytest.mark.parametrize("extract", [openai_usage, anthropic_usage, gemini_usage])
def test_missing_usage_is_an_error_not_zero(extract: Any) -> None:
    with pytest.raises(UsageError, match="carries no"):
        extract({"choices": []})


def test_usage_validation_and_total() -> None:
    assert Usage(1, 2, 3).total_tokens == 6
    assert explicit_usage(input_tokens=1, output_tokens=2, cached_input_tokens=3) == Usage(1, 2, 3)
    for bad in (-1, 1.0, True, None, "1"):
        with pytest.raises(UsageError, match="output_tokens"):
            Usage(1, bad)  # type: ignore[arg-type]
