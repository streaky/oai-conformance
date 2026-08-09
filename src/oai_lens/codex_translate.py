"""Translate the ChatGPT Codex backend into the public OpenAI wire shape."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from openai import OpenAI


class CodexTransport(httpx.BaseTransport):
    """Expose Responses and Chat Completions over the Codex Responses subset."""

    def __init__(self, upstream: OpenAI) -> None:
        """Retain the authenticated upstream client and continuation state."""
        self._upstream: OpenAI = upstream
        self._continuations: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _input_items(value: object) -> list[dict[str, Any]]:
        if isinstance(value, str):
            return [{"role": "user", "content": value}]
        if isinstance(value, list):
            return value
        raise ValueError("Responses input must be a string or list")

    def _responses_request(self, body: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        request_input = self._input_items(body.get("input", []))
        previous_id = body.get("previous_response_id")
        if isinstance(previous_id, str):
            try:
                request_input = [*self._continuations[previous_id], *request_input]
            except KeyError as error:
                raise ValueError(f"unknown previous_response_id: {previous_id}") from error

        arguments = {
            "model": body["model"],
            "input": request_input,
            "store": False,
        }
        for name in ("tools", "tool_choice"):
            if name in body:
                arguments[name] = body[name]

        events: list[Any] = []
        output: list[dict[str, Any]] = []
        with self._upstream.responses.stream(  # pyright: ignore[reportCallIssue, reportArgumentType]
            **arguments
        ) as stream:
            for event in stream:
                events.append(event)
                if event.type == "response.output_item.done":
                    output.append(event.item.model_dump(mode="json", exclude_none=True))
            final = stream.get_final_response()

        final_data = final.model_dump(mode="json", exclude_none=True)
        final_data["output"] = output
        self._continuations[final.id] = [*request_input, *output]
        return events, final_data

    @staticmethod
    def _response_sse(events: list[Any], final_data: dict[str, Any]) -> bytes:
        frames: list[str] = []
        for event in events:
            data = event.model_dump(mode="json", exclude_none=True)
            if event.type == "response.completed":
                data["response"] = final_data
            frames.append(f"event: {event.type}\ndata: {json.dumps(data)}\n\n")
        return "".join(frames).encode()

    @staticmethod
    def _chat_input(messages: object) -> list[dict[str, Any]]:
        if not isinstance(messages, list):
            raise ValueError("Chat messages must be a list")
        return [
            {"role": message["role"], "content": message.get("content", "")} for message in messages
        ]

    def _chat_response(self, body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        response_body = {
            "model": body["model"],
            "input": self._chat_input(body.get("messages")),
        }
        events, translated = self._responses_request(response_body)
        deltas = [event.delta for event in events if event.type == "response.output_text.delta"]
        text = "".join(deltas)
        created = int(translated.get("created_at", time.time()))
        completion = {
            "id": translated["id"].replace("resp_", "chatcmpl_", 1),
            "object": "chat.completion",
            "created": created,
            "model": translated["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": translated.get("usage"),
        }
        return completion, deltas

    @staticmethod
    def _chat_sse(completion: dict[str, Any], deltas: list[str]) -> bytes:
        common = {
            "id": completion["id"],
            "object": "chat.completion.chunk",
            "created": completion["created"],
            "model": completion["model"],
        }
        frames = []
        for index, delta in enumerate(deltas):
            choice_delta = {"content": delta}
            if index == 0:
                choice_delta["role"] = "assistant"
            chunk = {
                **common,
                "choices": [{"index": 0, "delta": choice_delta, "finish_reason": None}],
            }
            frames.append(f"data: {json.dumps(chunk)}\n\n")
        terminal = {**common, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        frames.extend((f"data: {json.dumps(terminal)}\n\n", "data: [DONE]\n\n"))
        return "".join(frames).encode()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        """Translate one SDK HTTP request into a Codex Responses stream."""
        body = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            events, final_data = self._responses_request(body)
            if body.get("stream"):
                content = self._response_sse(events, final_data)
                content_type = "text/event-stream"
            else:
                content = json.dumps(final_data).encode()
                content_type = "application/json"
        elif request.url.path.endswith("/chat/completions"):
            completion, deltas = self._chat_response(body)
            if body.get("stream"):
                content = self._chat_sse(completion, deltas)
                content_type = "text/event-stream"
            else:
                content = json.dumps(completion).encode()
                content_type = "application/json"
        else:
            return httpx.Response(404, json={"error": {"message": "unsupported translated path"}})
        return httpx.Response(
            200, content=content, headers={"content-type": content_type}, request=request
        )
