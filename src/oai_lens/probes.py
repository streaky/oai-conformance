"""Universal black-box probes implemented through the official OpenAI SDK."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai import OpenAI
    from openai.types.responses import Response

    from oai_lens.config import AppConfig


@dataclass(frozen=True)
class Probe:
    """A single observable conformance contract."""

    name: str
    suite: str
    run: Callable[[OpenAI, AppConfig], dict[str, Any]]


def _responses_core(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        input=[{"role": "user", "content": "Reply with only: OK"}],
        max_output_tokens=16,
        store=False,
    )
    if not response.id or response.object != "response":
        raise AssertionError("SDK response lacks a valid id or object discriminator")
    if response.status not in {"completed", "incomplete"}:
        raise AssertionError(f"unexpected response status: {response.status}")
    if not response.output or not response.output_text:
        raise AssertionError("response has no SDK-consumable output or output_text")
    if response.usage is None:
        raise AssertionError("response has no usage object")
    return response.model_dump(mode="json", exclude_none=True)


def _responses_messages(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        input=[{"role": "user", "content": "Reply with only: YES"}],
        max_output_tokens=16,
        store=False,
    )
    if not response.output_text:
        raise AssertionError("message-style input produced no output text")
    return {"object": response.object, "status": response.status, "has_text": True}


def _responses_stream(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    event_types: list[str] = []
    deltas: list[str] = []
    with client.responses.stream(
        model=config.target.model,
        input=[{"role": "user", "content": "Reply with only: OK"}],
        max_output_tokens=16,
        store=False,
    ) as stream:
        for event in stream:
            event_types.append(event.type)
            if event.type == "response.output_text.delta":
                deltas.append(event.delta)
        response = stream.get_final_response()
    if not deltas:
        raise AssertionError("stream emitted no output text deltas")
    terminal = [item for item in event_types if item in {"response.completed", "response.failed"}]
    if len(terminal) != 1:
        raise AssertionError(f"expected exactly one terminal event, observed {terminal}")
    if event_types[-1] != terminal[0]:
        raise AssertionError("terminal event was not the final event")
    return {
        "event_types": event_types,
        "delta_count": len(deltas),
        "status": response.status,
    }


def _find_function_call(response: Response) -> Any:  # noqa: ANN401 - SDK union member
    for item in response.output:
        if item.type == "function_call":
            return item
    raise AssertionError("response did not select the requested function")


def _tools_lifecycle(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    tool = {
        "type": "function",
        "name": "get_color",
        "description": "Return the requested object's color",
        "parameters": {
            "type": "object",
            "properties": {"object": {"type": "string"}},
            "required": ["object"],
            "additionalProperties": False,
        },
        "strict": True,
    }
    first = client.responses.create(
        model=config.target.model,
        input=[{"role": "user", "content": "Use get_color for the sky."}],
        tools=[tool],
        tool_choice={"type": "function", "name": "get_color"},
        max_output_tokens=64,
        store=False,
    )
    call = _find_function_call(first)
    arguments = json.loads(call.arguments)
    if call.name != "get_color" or not isinstance(arguments.get("object"), str):
        raise AssertionError("function name or JSON arguments are invalid")
    second = client.responses.create(
        model=config.target.model,
        previous_response_id=first.id,
        input=[{"type": "function_call_output", "call_id": call.call_id, "output": "blue"}],
        tools=[tool],
        max_output_tokens=32,
        store=False,
    )
    if not second.output_text:
        raise AssertionError("model did not continue after function output")
    return {
        "call_id": call.call_id,
        "name": call.name,
        "arguments": arguments,
        "continued": True,
    }


def _vision_data_url(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    image = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAEAAAABAAQMAAACQp+OdAAAAIGNIUk0AAHomAACAhAAA+gAAAIDo"
        "AAB1MAAA6mAAADqYAAAXcJy6UTwAAAAGUExURf8AAP///0EdNBEAAAABYktHRAH/Ai3eAAAAB3RJ"
        "TUUH6ggJBBsN5v2J9AAAACV0RVh0ZGF0ZTpjcmVhdGUAMjAyNi0wOC0wOVQwNDoyNzoxMyswMDow"
        "MC38/QQAAAAldEVYdGRhdGU6bW9kaWZ5ADIwMjYtMDgtMDlUMDQ6Mjc6MTMrMDA6MDBcoUW4AAAA"
        "KHRFWHRkYXRlOnRpbWVzdGFtcAAyMDI2LTA4LTA5VDA0OjI3OjEzKzAwOjAwC7RkZwAAAA9JREFU"
        "KM9jYBgFo4B8AAACQAABjMWrdwAAAABJRU5ErkJggg=="
    )
    response = client.responses.create(
        model=config.target.model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Name the color. One word."},
                    {"type": "input_image", "image_url": image, "detail": "low"},
                ],
            }
        ],
        max_output_tokens=16,
        store=False,
    )
    text = response.output_text.lower()
    if "red" not in text:
        raise AssertionError(f"expected concept 'red' in vision response, observed {text!r}")
    return {"expected_concepts": ["red"], "matched": True}


def _chat_core(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    completion = client.chat.completions.create(
        model=config.target.model,
        messages=[
            {"role": "system", "content": "Answer tersely."},
            {"role": "user", "content": "Reply with only: OK"},
        ],
        max_tokens=16,
    )
    if completion.object != "chat.completion" or not completion.choices:
        raise AssertionError("SDK could not consume chat completion structure")
    if not completion.choices[0].message.content:
        raise AssertionError("chat completion has no message content")
    return completion.model_dump(mode="json", exclude_none=True)


def _chat_stream(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    chunks = client.chat.completions.create(
        model=config.target.model,
        messages=[{"role": "user", "content": "Reply with only: OK"}],
        max_tokens=16,
        stream=True,
    )
    count = 0
    finish_reasons: list[str] = []
    for chunk in chunks:
        count += 1
        finish_reasons.extend(
            choice.finish_reason for choice in chunk.choices if choice.finish_reason is not None
        )
    if count == 0 or len(finish_reasons) != 1:
        raise AssertionError("chat stream must contain chunks and exactly one finish reason")
    return {"chunk_count": count, "finish_reason": finish_reasons[0]}


PROBES = (
    Probe("responses.core.simple_text", "responses", _responses_core),
    Probe("responses.core.message_input", "responses", _responses_messages),
    Probe("responses.streaming.lifecycle", "streaming", _responses_stream),
    Probe("tools.call_result_continuation", "tools", _tools_lifecycle),
    Probe("vision.data_url", "vision", _vision_data_url),
    Probe("chat.core.messages", "chat", _chat_core),
    Probe("chat.streaming.lifecycle", "chat", _chat_stream),
)
