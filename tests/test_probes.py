"""Focused contracts for the expanded probe corpus."""

from types import SimpleNamespace
from typing import cast

from oai_lens.suites.openai_api import PROBES, _long_context, _usage


def test_expanded_probe_names_remain_independently_reported() -> None:
    """Compound hosted-tool behavior does not hide focused capability failures."""
    names = {probe.name for probe in PROBES}

    assert {
        "responses.context.long_cached",
        "responses.context.stateless_replay",
        "responses.structured.strict_parse",
        "responses.streaming.incomplete",
        "chat.context.long_cached",
        "chat.structured.strict_parse",
        "tools.call_multiple",
        "tools.call_streaming",
        "tools.web_search.lifecycle",
        "tools.container.shell",
        "tools.container.generated_javascript",
        "tools.file_search.lifecycle",
        "vision.transport_variants",
        "errors.invalid_previous_response",
        "errors.invalid_tool_schema",
    } <= names


def test_long_context_fixture_is_substantial_and_deterministic() -> None:
    """The longer probe spans many records without approaching model limits."""
    fixture = _long_context()

    assert fixture.count("Record ") == 1024
    assert "BEGIN_FACT: amber-orchid-731" in fixture
    assert "END_FACT: cobalt-raven-946" in fixture
    assert len(fixture) > 50_000


def test_usage_preserves_details_and_computes_cache_ratios() -> None:
    """Reports retain provider fields while deriving accounting invariants."""
    usage = SimpleNamespace(
        model_dump=lambda **_kwargs: {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 40},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 5},
            "total_tokens": 120,
        }
    )

    observation = _usage(cast("object", usage))

    assert observation["counts"]["input_tokens_details"]["cached_tokens"] == 40
    assert observation["invariants"] == {
        "non_negative": True,
        "total_consistent": True,
        "input_details_within_total": True,
        "output_details_within_total": True,
    }
    assert observation["ratios"] == {"cached_input": 0.4, "cached_overall": 1 / 3}
