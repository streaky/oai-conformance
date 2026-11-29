"""Conformance probes for the public OpenAI API, using the official SDK."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from openai import APIStatusError
from pydantic import BaseModel, ConfigDict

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
_EXPECTED_STRUCTURED_COUNT = 2
_EXPECTED_FUNCTION_CALLS = 2
_FIXTURES = Path(__file__).parents[1] / "fixtures"
_REMOTE_BLUE_IMAGE = (
    "https://raw.githubusercontent.com/github/explore/main/topics/python/python.png"
)


class _StructuredAnswer(BaseModel):
    """Strict schema used to exercise SDK parsing paths."""

    model_config = ConfigDict(extra="forbid")

    color: str
    count: int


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
    """Load the persistent deterministic long-context fixture."""
    return (_FIXTURES / "long-context.txt").read_text(encoding="utf-8")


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


def _responses_structured(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    response = client.responses.parse(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input="Return color red and count 2.",
        text_format=_StructuredAnswer,
        max_output_tokens=64,
        store=False,
    )
    parsed = response.output_parsed
    if (
        parsed is None
        or parsed.color.lower() != "red"
        or parsed.count != _EXPECTED_STRUCTURED_COUNT
    ):
        raise AssertionError(f"SDK did not parse the strict structured response: {parsed!r}")
    refusals = [
        item.refusal
        for output in response.output
        if output.type == "message"
        for item in output.content
        if item.type == "refusal"
    ]
    return {
        "parsed": True,
        "value": parsed.model_dump(mode="json"),
        "refusals": refusals,
        "usage": [_usage(response.usage)],
    }


def _responses_incomplete(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    event_types: list[str] = []
    response = None
    events = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input="Write exactly 200 distinct numbered words, with no abbreviations.",
        max_output_tokens=16,
        store=False,
        stream=True,
    )
    for event in events:
        event_types.append(event.type)
        if event.type == "response.incomplete":
            response = event.response
    if response is None:
        raise AssertionError(f"stream emitted no incomplete terminal response: {event_types!r}")
    if response.status != "incomplete" or response.incomplete_details is None:
        raise AssertionError(
            f"tiny output budget did not produce incomplete response details: {response.status}"
        )
    if not event_types or event_types[-1] != "response.incomplete":
        raise AssertionError(f"unexpected incomplete stream terminal events: {event_types!r}")
    return {
        "status": response.status,
        "incomplete_details": response.incomplete_details.model_dump(
            mode="json", exclude_none=True
        ),
        "terminal_event": event_types[-1],
        "event_types": event_types,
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


def _streaming_tool_call(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    tool: FunctionToolParam = {
        "type": "function",
        "name": "lookup_code",
        "description": "Look up one exact code",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
        "strict": True,
    }
    event_types: list[str] = []
    deltas: list[str] = []
    with client.responses.stream(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input="Call lookup_code with code KESTREL-4821.",
        tools=[tool],
        tool_choice={"type": "function", "name": "lookup_code"},
        max_output_tokens=64,
        store=False,
    ) as stream:
        for event in stream:
            event_types.append(event.type)
            if event.type == "response.function_call_arguments.delta":
                deltas.append(event.delta)
        response = stream.get_final_response()
    call = _find_function_call(response)
    if json.loads(call.arguments) != {"code": _FILE_SEARCH_CODE}:
        raise AssertionError(f"streamed function arguments are invalid: {call.arguments!r}")
    required = {
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    }
    if not required.issubset(event_types):
        raise AssertionError(f"stream omitted function lifecycle events: {event_types!r}")
    return {
        "event_types": event_types,
        "argument_delta_count": len(deltas),
        "arguments_valid": True,
        "usage": [_usage(response.usage)],
    }


def _multiple_tool_calls(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    tool: FunctionToolParam = {
        "type": "function",
        "name": "get_color",
        "description": "Return the requested object's color; call once per object",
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
        input=(
            "Emit two get_color calls in this single response before waiting for results: "
            "one with object sky and one with object grass. Do not stop after the first call."
        ),
        tools=[tool],
        tool_choice="required",
        parallel_tool_calls=True,
        max_output_tokens=128,
        store=True,
    )
    calls = [item for item in first.output if item.type == "function_call"]
    if (
        len(calls) != _EXPECTED_FUNCTION_CALLS
        or len({call.call_id for call in calls}) != _EXPECTED_FUNCTION_CALLS
    ):
        raise AssertionError(f"expected two independent function calls, observed {len(calls)}")
    outputs = [
        {
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": "blue" if json.loads(call.arguments)["object"].lower() == "sky" else "green",
        }
        for call in calls
    ]
    second = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        previous_response_id=first.id,
        input=cast("Any", outputs),
        tools=[tool],
        tool_choice="none",
        max_output_tokens=256,
        store=True,
    )
    if not second.output_text:
        raise AssertionError("model did not continue after multiple function outputs")
    return {
        "call_count": len(calls),
        "unique_call_ids": True,
        "continued": True,
        "usage": [_usage(first.usage), _usage(second.usage)],
    }


def _stateless_replay(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    first = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input="A fictional sailboat is named Amber Finch. Write a sentence that names the boat.",
        include=["reasoning.encrypted_content"],
        max_output_tokens=256,
        store=False,
    )
    boat_name = "amber finch"
    if boat_name not in first.output_text.casefold():
        raise AssertionError(f"first response did not name the boat: {first.output_text!r}")
    replay = [item.model_dump(mode="json", exclude_none=True) for item in first.output]
    replay.append({"role": "user", "content": "What was the boat's name? Reply with its name."})
    second = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input=cast("Any", replay),
        include=["reasoning.encrypted_content"],
        max_output_tokens=256,
        store=False,
    )
    if boat_name not in second.output_text.casefold():
        raise AssertionError(f"stateless replay lost prior context: {second.output_text!r}")
    reasoning = [item for item in first.output if item.type == "reasoning"]
    return {
        "replayed_output_items": len(first.output),
        "reasoning_item_count": len(reasoning),
        "reasoning_encrypted": [
            bool(getattr(item, "encrypted_content", None)) for item in reasoning
        ],
        "matched": True,
        "usage": [_usage(first.usage), _usage(second.usage)],
    }


def _error_observation(error: APIStatusError) -> dict[str, Any]:
    body = error.body if isinstance(error.body, dict) else {}
    envelope = body.get("error", body)
    return {
        "sdk_exception": type(error).__name__,
        "status_code": error.status_code,
        "error": {key: envelope.get(key) for key in ("type", "code", "param")},
        "has_message": isinstance(envelope.get("message"), str),
    }


def _invalid_previous_response(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    try:
        client.responses.create(
            model=config.target.model,
            service_tier=config.target.service_tier,
            previous_response_id="resp_oai_lens_nonexistent",
            input="Continue.",
            max_output_tokens=16,
        )
    except APIStatusError as error:
        return _error_observation(error)
    raise AssertionError("invalid previous_response_id unexpectedly succeeded")


def _invalid_tool_schema(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    invalid_tool = {
        "type": "function",
        "name": "broken",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "not-a-json-schema-type"}},
        },
        "strict": True,
    }
    try:
        client.responses.create(
            model=config.target.model,
            service_tier=config.target.service_tier,
            input="Call broken.",
            tools=cast("Any", [invalid_tool]),
            max_output_tokens=16,
        )
    except APIStatusError as error:
        return _error_observation(error)
    raise AssertionError("invalid tool schema unexpectedly succeeded")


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


def _image_data_url() -> str:
    encoded = base64.b64encode((_FIXTURES / "red.png").read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _vision_response(
    client: OpenAI, config: AppConfig, images: list[dict[str, Any]], expected: list[str]
) -> dict[str, Any]:
    response = client.responses.create(
        model=config.target.model,
        service_tier=config.target.service_tier,
        input=cast(
            "Any",
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "For each image, name its one or two main colors. "
                            "Use basic color words and give one answer per image, in order.",
                        },
                        *images,
                    ],
                }
            ],
        ),
        max_output_tokens=256,
        store=False,
    )
    text = response.output_text.lower()
    if any(concept not in text for concept in expected):
        raise AssertionError(
            f"expected concepts {expected!r} in vision response, observed {text!r}"
        )
    return {"matched": True, "usage": _usage(response.usage)}


def _vision_data_url(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    observation = _vision_response(
        client,
        config,
        [{"type": "input_image", "image_url": _image_data_url(), "detail": "low"}],
        ["red"],
    )
    return {
        "expected_concepts": ["red"],
        "matched": observation["matched"],
        "usage": [observation["usage"]],
    }


def _vision_transports(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    file_id: str | None = None
    try:
        uploaded = client.files.create(
            file=("sample.png", (_FIXTURES / "red.png").read_bytes(), "image/png"),
            purpose="vision",
        )
        file_id = uploaded.id
        remote = _vision_response(
            client,
            config,
            [{"type": "input_image", "image_url": _REMOTE_BLUE_IMAGE, "detail": "low"}],
            ["blue"],
        )
        uploaded_image = _vision_response(
            client,
            config,
            [{"type": "input_image", "file_id": file_id, "detail": "low"}],
            ["red"],
        )
        mixed = _vision_response(
            client,
            config,
            [
                {"type": "input_image", "image_url": _REMOTE_BLUE_IMAGE, "detail": "low"},
                {"type": "input_image", "file_id": file_id, "detail": "low"},
            ],
            ["blue", "red"],
        )
        return {
            "remote_url": remote["matched"],
            "uploaded_file": uploaded_image["matched"],
            "mixed_two_image": mixed["matched"],
            "usage": [remote["usage"], uploaded_image["usage"], mixed["usage"]],
        }
    finally:
        if file_id is not None:
            client.files.delete(file_id)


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


def _chat_structured(client: OpenAI, config: AppConfig) -> dict[str, Any]:
    completion = client.chat.completions.parse(
        model=config.target.model,
        service_tier=config.target.service_tier,
        messages=[{"role": "user", "content": "Return color red and count 2."}],
        response_format=_StructuredAnswer,
        max_completion_tokens=64,
    )
    message = completion.choices[0].message
    parsed = message.parsed
    if (
        parsed is None
        or parsed.color.lower() != "red"
        or parsed.count != _EXPECTED_STRUCTURED_COUNT
    ):
        raise AssertionError(f"SDK did not parse the strict chat response: {parsed!r}")
    return {
        "parsed": True,
        "value": parsed.model_dump(mode="json"),
        "refusal": message.refusal,
        "usage": [_usage(completion.usage)],
    }


PROBES = (
    Probe("responses.core.simple_text", "responses", _responses_core),
    Probe("responses.core.message_input", "responses", _responses_messages),
    Probe("responses.structured.strict_parse", "responses", _responses_structured),
    Probe("responses.streaming.lifecycle", "streaming", _responses_stream),
    Probe("responses.streaming.incomplete", "streaming", _responses_incomplete),
    Probe("responses.context.long_cached", "responses", _responses_long_context),
    Probe("responses.context.stateless_replay", "responses", _stateless_replay),
    Probe("tools.call_result_continuation", "tools", _tools_lifecycle),
    Probe("tools.call_multiple", "tools", _multiple_tool_calls),
    Probe("tools.call_streaming", "streaming", _streaming_tool_call),
    Probe("tools.web_search.lifecycle", "tools", _web_search),
    Probe("tools.container.shell", "tools", _container_shell),
    Probe("tools.container.generated_javascript", "tools", _generated_javascript),
    Probe("tools.file_search.lifecycle", "tools", _file_search),
    Probe("vision.data_url", "vision", _vision_data_url),
    Probe("vision.transport_variants", "vision", _vision_transports),
    Probe("errors.invalid_previous_response", "errors", _invalid_previous_response),
    Probe("errors.invalid_tool_schema", "errors", _invalid_tool_schema),
    Probe("chat.core.messages", "chat", _chat_core),
    Probe("chat.structured.strict_parse", "chat", _chat_structured),
    Probe("chat.streaming.lifecycle", "chat", _chat_stream),
    Probe("chat.context.long_cached", "chat", _chat_long_context),
)
