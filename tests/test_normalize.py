"""Behavioral tests for deterministic normalization."""

from oai_lens.normalize import normalize


def test_normalize_replaces_nondeterminism_and_sorts_keys() -> None:
    """IDs and timestamps vary while structure and semantic values remain."""
    observation = {
        "z": "kept",
        "id": "resp_abc123",
        "nested": [{"created_at": 123456, "call_id": "call_456", "value": 3}],
        "prompt_cache_key": "cache-user-specific",
        "safety_identifier": "user-account-specific",
    }

    assert normalize(observation) == {
        "id": "<id>",
        "nested": [{"call_id": "<call_id>", "created_at": "<timestamp>", "value": 3}],
        "prompt_cache_key": "<prompt_cache_key>",
        "safety_identifier": "<safety_identifier>",
        "z": "kept",
    }
