"""Behavioral tests for the Codex-to-OpenAI transport adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Self

import httpx

from oai_lens.codex_translate import CodexTransport


class _Dumpable(SimpleNamespace):
    def model_dump(self, **_kwargs: object) -> dict[str, Any]:
        return vars(self)


class _Stream:
    def __init__(self, events: list[_Dumpable], final: _Dumpable) -> None:
        self._events = events
        self._final = final

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def __iter__(self) -> Iterator[_Dumpable]:
        return iter(self._events)

    def get_final_response(self) -> _Dumpable:
        return self._final


class _Responses:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def stream(self, **request: Any) -> _Stream:  # noqa: ANN401
        self.requests.append(request)
        response_id = f"resp_{len(self.requests)}"
        if request.get("tools") and len(self.requests) == 1:
            item = _Dumpable(
                type="function_call",
                id="fc_1",
                call_id="call_1",
                name="get_color",
                arguments='{"object":"sky"}',
            )
            events = [_Dumpable(type="response.output_item.done", item=item)]
        else:
            item = _Dumpable(
                type="message",
                id="msg_1",
                role="assistant",
                content=[{"type": "output_text", "text": "OK", "annotations": []}],
            )
            events = [
                _Dumpable(type="response.output_text.delta", delta="OK"),
                _Dumpable(type="response.output_item.done", item=item),
            ]
        final = _Dumpable(
            id=response_id,
            object="response",
            created_at=1,
            model=request["model"],
            status="completed",
            output=[],
            usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )
        events.append(_Dumpable(type="response.completed", response=final))
        return _Stream(events, final)


class _Upstream:
    def __init__(self) -> None:
        self.responses = _Responses()


def _request(path: str, body: dict[str, Any]) -> httpx.Request:
    return httpx.Request("POST", f"https://api.openai.com/v1/{path}", json=body)


def test_responses_translation_rebuilds_output_and_normalizes_request() -> None:
    """Non-streaming public requests are aggregated from mandatory Codex SSE."""
    upstream = _Upstream()
    transport = CodexTransport(upstream)  # pyright: ignore[reportArgumentType]

    response = transport.handle_request(
        _request(
            "responses",
            {"model": "demo", "input": "hello", "max_output_tokens": 16},
        )
    )

    document = response.json()
    assert document["output"][0]["content"][0]["text"] == "OK"
    assert upstream.responses.requests == [
        {"model": "demo", "input": [{"role": "user", "content": "hello"}], "store": False}
    ]


def test_tool_continuation_replays_prior_items_without_server_storage() -> None:
    """Public previous-response continuation becomes stateless Codex input replay."""
    upstream = _Upstream()
    transport = CodexTransport(upstream)  # pyright: ignore[reportArgumentType]
    first = transport.handle_request(
        _request(
            "responses",
            {
                "model": "demo",
                "input": "use the tool",
                "tools": [{"type": "function", "name": "get_color"}],
            },
        )
    ).json()

    transport.handle_request(
        _request(
            "responses",
            {
                "model": "demo",
                "previous_response_id": first["id"],
                "input": [{"type": "function_call_output", "call_id": "call_1", "output": "blue"}],
            },
        )
    )

    replay = upstream.responses.requests[1]["input"]
    assert [item["type"] for item in replay[1:]] == ["function_call", "function_call_output"]


def test_chat_stream_is_synthesized_from_responses_deltas() -> None:
    """Chat clients receive valid chunks and one terminal finish reason."""
    transport = CodexTransport(_Upstream())  # pyright: ignore[reportArgumentType]

    response = transport.handle_request(
        _request(
            "chat/completions",
            {"model": "demo", "messages": [{"role": "user", "content": "hello"}], "stream": True},
        )
    )
    body = response.content.decode()

    assert '"object": "chat.completion.chunk"' in body
    assert body.count('"finish_reason": "stop"') == 1
    assert body.endswith("data: [DONE]\n\n")
