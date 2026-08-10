"""Universal black-box probes implemented through the official OpenAI SDK."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai import OpenAI
    from openai.types.chat import ChatCompletionUserMessageParam
    from openai.types.responses import FunctionToolParam, Response, ResponseFunctionToolCall

    from oai_lens.config import AppConfig

_LONG_CONTEXT_CACHE_KEY = "oai-lens-long-context-v1"
_LONG_CONTEXT_START = "amber-orchid-731"
_LONG_CONTEXT_END = "cobalt-raven-946"
_FILE_SEARCH_CODE = "KESTREL-4821"
_FILE_SEARCH_OWNER = "Liora Chen"


@dataclass(frozen=True)
class Probe:
    """A single observable conformance contract."""

    name: str
    suite: str
    run: Callable[[OpenAI, AppConfig], dict[str, Any]]


def _usage(value: Any) -> dict[str, Any]:  # noqa: ANN401 - accepts SDK usage unions
    """Retain usage data and derive tokenizer-independent validity statistics."""
    if value is None:
        raise AssertionError("response has no usage object")
    counts = value.model_dump(mode="json", exclude_none=True)
    input_tokens = counts.get("input_tokens", counts.get("prompt_tokens"))
    output_tokens = counts.get("output_tokens", counts.get("completion_tokens"))
    total_tokens = counts.get("total_tokens")
    input_details = counts.get("input_tokens_details", counts.get("prompt_tokens_details", {}))
    output_details = counts.get(
        "output_tokens_details", counts.get("completion_tokens_details", {})
    )
    cached_input = input_details.get("cached_tokens")
    cached_output = output_details.get("cached_tokens")
    numeric_counts = [
        item for item in (input_tokens, output_tokens, total_tokens) if isinstance(item, int)
    ]
    detail_counts = [
        item
        for details in (input_details, output_details)
        for item in details.values()
        if isinstance(item, int) and not isinstance(item, bool)
    ]
    invariants = {
        "non_negative": all(item >= 0 for item in [*numeric_counts, *detail_counts]),
        "total_consistent": (
            total_tokens == input_tokens + output_tokens
            if all(isinstance(item, int) for item in (input_tokens, output_tokens, total_tokens))
            else None
        ),
        "input_details_within_total": (
            all(
                not isinstance(item, int) or isinstance(item, bool) or item <= input_tokens
                for item in input_details.values()
            )
            if isinstance(input_tokens, int)
            else None
        ),
        "output_details_within_total": (
            all(
                not isinstance(item, int) or isinstance(item, bool) or item <= output_tokens
                for item in output_details.values()
            )
            if isinstance(output_tokens, int)
            else None
        ),
    }
    ratios: dict[str, float] = {}
    if isinstance(input_tokens, int) and input_tokens > 0 and isinstance(cached_input, int):
        ratios["cached_input"] = cached_input / input_tokens
    if isinstance(output_tokens, int) and output_tokens > 0 and isinstance(cached_output, int):
        ratios["cached_output"] = cached_output / output_tokens
    if isinstance(total_tokens, int) and total_tokens > 0:
        cached_total = sum(item for item in (cached_input, cached_output) if isinstance(item, int))
        if isinstance(cached_input, int) or isinstance(cached_output, int):
            ratios["cached_overall"] = cached_total / total_tokens
    return {"counts": counts, "invariants": invariants, "ratios": ratios}


def _long_context() -> str:
    """Build a deterministic, substantial fixture without storing a bulky generated file."""
    records = "\n".join(
        f"Record {index:04d}: calibration datum {index * 17 % 997:03d}; retain this row."
        for index in range(1, 1025)
    )
    return (
        f"BEGIN_FACT: {_LONG_CONTEXT_START}\n"
        f"{records}\n"
        f"END_FACT: {_LONG_CONTEXT_END}\n"
        "Return the BEGIN_FACT and END_FACT values, in that order, separated by one space."
    )


def _assert_long_context_answer(text: str) -> None:
    if _LONG_CONTEXT_START not in text or _LONG_CONTEXT_END not in text:
        raise AssertionError(f"long-context response omitted expected facts: {text!r}")


def _responses_core(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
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
    return {
        "object": response.object,
        "status": response.status,
        "has_output": True,
        "usage": [_usage(response.usage)],
    }


def _responses_messages(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input=[{"role": "user", "content": "Reply with only: YES"}],
        max_output_tokens=16,
        store=False,
    )
    if not response.output_text:
        raise AssertionError("message-style input produced no output text")
    return {
        "object": response.object,
        "status": response.status,
        "has_text": True,
        "usage": [_usage(response.usage)],
    }


def _responses_stream(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    event_types: list[str] = []
    deltas: list[str] = []
    with client.responses.stream(
        model=config.target.model,
        service_tier=config.target.service_tier,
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
        "usage": [_usage(response.usage)],
    }


def _responses_long_context(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    prompt = _long_context()
    responses = [
        client.responses.create(
            model=config.target.model,
            service_tier=config.target.service_tier,
            input=prompt,
            max_output_tokens=64,
            prompt_cache_key=f"{_LONG_CONTEXT_CACHE_KEY}-responses",
            store=False,
        )
        for _ in range(2)
    ]
    for response in responses:
        _assert_long_context_answer(response.output_text)
    return {
        "fixture_records": 1024,
        "matched": [True, True],
        "statuses": [response.status for response in responses],
        "usage": [_usage(response.usage) for response in responses],
    }


def _find_function_call(response: Response) -> ResponseFunctionToolCall:
    for item in response.output:
        if item.type == "function_call":
            return item
    raise AssertionError("response did not select the requested function")


def _tools_lifecycle(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    tool: FunctionToolParam = {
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
        service_tier=config.target.service_tier,
        input=[{"role": "user", "content": "Use get_color for the sky."}],
        tools=[tool],
        tool_choice={"type": "function", "name": "get_color"},
        max_output_tokens=64,
        store=True,
    )
    call = _find_function_call(first)
    arguments = json.loads(call.arguments)
    if call.name != "get_color" or not isinstance(arguments.get("object"), str):
        raise AssertionError("function name or JSON arguments are invalid")
    second = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        previous_response_id=first.id,
        input=[{"type": "function_call_output", "call_id": call.call_id, "output": "blue"}],
        tools=[tool],
        max_output_tokens=32,
        store=True,
    )
    if not second.output_text:
        raise AssertionError("model did not continue after function output")
    return {
        "name": call.name,
        "arguments_valid": True,
        "continued": True,
        "usage": [_usage(first.usage), _usage(second.usage)],
    }


def _annotations(response: Response) -> list[str]:
    return [
        annotation.type
        for item in response.output
        if item.type == "message"
        for content in item.content
        if content.type == "output_text"
        for annotation in content.annotations
    ]


def _web_search(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input=(
            "Search the IANA reserved domains page and name the three domains reserved "
            "for documentation examples. Answer tersely and cite the source."
        ),
        tools=[
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["iana.org"]},
                "search_context_size": "low",
            }
        ],
        tool_choice="required",
        max_output_tokens=256,
        store=False,
    )
    text = response.output_text.lower()
    expected = ("example.com", "example.net", "example.org")
    if not all(value in text for value in expected):
        raise AssertionError(f"web search omitted expected reserved domains: {text!r}")
    search_calls = [item for item in response.output if item.type == "web_search_call"]
    annotations = _annotations(response)
    if not search_calls or "url_citation" not in annotations:
        raise AssertionError("web search response lacks call or citation lifecycle data")
    return {
        "item_types": [item.type for item in response.output],
        "call_statuses": [item.status for item in search_calls],
        "annotation_types": annotations,
        "expected_concepts": list(expected),
        "matched": True,
        "usage": [_usage(response.usage)],
    }


def _shell_response(
    client: OpenAI, config: AppConfig, prompt: str, expected_marker: str
) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input=prompt,
        tools=[
            {
                "type": "shell",
                "environment": {
                    "type": "container_auto",
                    "memory_limit": "1g",
                    "network_policy": {"type": "disabled"},
                },
            }
        ],
        tool_choice={"type": "shell"},
        max_output_tokens=512,
        store=False,
    )
    shell_calls = [item for item in response.output if item.type == "shell_call"]
    if not shell_calls or expected_marker not in response.output_text:
        raise AssertionError(
            f"container response lacks shell lifecycle or marker {expected_marker!r}"
        )
    return {
        "item_types": [item.type for item in response.output],
        "call_statuses": [item.status for item in shell_calls],
        "environment_types": [
            item.environment.type for item in shell_calls if item.environment is not None
        ],
        "matched": True,
        "usage": [_usage(response.usage)],
    }


def _container_shell(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    return _shell_response(
        client,
        config,
        (
            "Use the hosted shell to calculate 17 + 25 without network access. "
            "After execution, answer with exactly CONTAINER_RESULT:42."
        ),
        "CONTAINER_RESULT:42",
    )


def _generated_javascript(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    return _shell_response(
        client,
        config,
        (
            "Create a dependency-free JavaScript function sumEvenSquares(values) that returns "
            "the sum of the squares of only the even numbers. Use the hosted shell and Node.js "
            "to execute it against [2,3,4], [], and [-2,5]. Include the function source in the "
            "final answer, followed by exactly JS_RESULTS:20,0,4."
        ),
        "JS_RESULTS:20,0,4",
    )


def _file_search(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    file_id: str | None = None
    vector_store_id: str | None = None
    try:
        fixture = (
            "Project Meridian operational record.\n"
            f"The launch code is {_FILE_SEARCH_CODE}.\n"
            f"The accountable owner is {_FILE_SEARCH_OWNER}.\n"
            "These values are synthetic conformance-test data.\n"
        ).encode()
        uploaded = client.files.create(
            file=("oai-lens-file-search.txt", io.BytesIO(fixture), "text/plain"),
            purpose="assistants",
        )
        file_id = uploaded.id
        vector_store = client.vector_stores.create(
            name="oai-lens-conformance",
            expires_after={"anchor": "last_active_at", "days": 1},
        )
        vector_store_id = vector_store.id
        indexed = client.vector_stores.files.create_and_poll(
            file_id,
            vector_store_id=vector_store_id,
        )
        if indexed.status != "completed":
            raise AssertionError(f"file indexing did not complete: {indexed.status}")
        response = client.responses.create(
            model=config.target.model,
            service_tier=config.target.service_tier,
            input=(
                "Use file search to report Project Meridian's launch code and accountable "
                "owner. Answer tersely and cite the file."
            ),
            tools=[
                {
                    "type": "file_search",
                    "vector_store_ids": [vector_store_id],
                    "max_num_results": 2,
                }
            ],
            tool_choice={"type": "file_search"},
            include=["file_search_call.results"],
            max_output_tokens=256,
            store=False,
        )
        text = response.output_text
        if _FILE_SEARCH_CODE not in text or _FILE_SEARCH_OWNER not in text:
            raise AssertionError(f"file search omitted expected fixture facts: {text!r}")
        calls = [item for item in response.output if item.type == "file_search_call"]
        annotations = _annotations(response)
        if not calls or "file_citation" not in annotations:
            raise AssertionError("file search response lacks call or citation lifecycle data")
        return {
            "index_status": indexed.status,
            "item_types": [item.type for item in response.output],
            "call_statuses": [item.status for item in calls],
            "result_counts": [len(item.results or []) for item in calls],
            "annotation_types": annotations,
            "matched": True,
            "usage": [_usage(response.usage)],
        }
    finally:
        if vector_store_id is not None:
            client.vector_stores.delete(vector_store_id)
        if file_id is not None:
            client.files.delete(file_id)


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
        service_tier=config.target.service_tier,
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
    return {
        "expected_concepts": ["red"],
        "matched": True,
        "usage": [_usage(response.usage)],
    }


def _chat_core(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    completion = client.chat.completions.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        messages=[
            {"role": "system", "content": "Answer tersely."},
            {"role": "user", "content": "Reply with only: OK"},
        ],
        max_completion_tokens=16,
    )
    if completion.object != "chat.completion" or not completion.choices:
        raise AssertionError("SDK could not consume chat completion structure")
    if not completion.choices[0].message.content:
        raise AssertionError("chat completion has no message content")
    return {
        "object": completion.object,
        "finish_reasons": [choice.finish_reason for choice in completion.choices],
        "has_text": True,
        "usage": [_usage(completion.usage)],
    }


def _chat_stream(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    chunks = client.chat.completions.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        messages=[{"role": "user", "content": "Reply with only: OK"}],
        max_completion_tokens=16,
        stream=True,
        stream_options={"include_usage": True},
    )
    count = 0
    finish_reasons: list[str] = []
    usage = None
    for chunk in chunks:
        count += 1
        finish_reasons.extend(
            choice.finish_reason for choice in chunk.choices if choice.finish_reason is not None
        )
        if chunk.usage is not None:
            usage = chunk.usage
    if count == 0 or len(finish_reasons) != 1:
        raise AssertionError("chat stream must contain chunks and exactly one finish reason")
    return {
        "chunk_count": count,
        "finish_reason": finish_reasons[0],
        "usage": [_usage(usage)],
    }


def _chat_long_context(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    messages: list[ChatCompletionUserMessageParam] = [{"role": "user", "content": _long_context()}]
    completions = [
        client.chat.completions.create(
            model=config.target.model,
            service_tier=config.target.service_tier,
            messages=messages,
            max_completion_tokens=64,
            prompt_cache_key=f"{_LONG_CONTEXT_CACHE_KEY}-chat",
        )
        for _ in range(2)
    ]
    for completion in completions:
        _assert_long_context_answer(completion.choices[0].message.content or "")
    return {
        "fixture_records": 1024,
        "matched": [True, True],
        "finish_reasons": [completion.choices[0].finish_reason for completion in completions],
        "usage": [_usage(completion.usage) for completion in completions],
    }


PROBES = (
    Probe("responses.core.simple_text", "responses", _responses_core),
    Probe("responses.core.message_input", "responses", _responses_messages),
    Probe("responses.streaming.lifecycle", "streaming", _responses_stream),
    Probe("responses.context.long_cached", "responses", _responses_long_context),
    Probe("tools.call_result_continuation", "tools", _tools_lifecycle),
    Probe("tools.web_search.lifecycle", "tools", _web_search),
    Probe("tools.container.shell", "tools", _container_shell),
    Probe("tools.container.generated_javascript", "tools", _generated_javascript),
    Probe("tools.file_search.lifecycle", "tools", _file_search),
    Probe("vision.data_url", "vision", _vision_data_url),
    Probe("chat.core.messages", "chat", _chat_core),
    Probe("chat.streaming.lifecycle", "chat", _chat_stream),
    Probe("chat.context.long_cached", "chat", _chat_long_context),
)
