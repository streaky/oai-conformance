"""Behavioral tests for debuggable HTTP exchange capture."""

import json

import httpx2

from oai_lens.wire import WireRecorder

HTTP_OK = 200


def test_recorder_preserves_request_and_response_data_without_secrets() -> None:
    """Reports retain wire data and redact authentication material."""
    recorder = WireRecorder()
    request = httpx2.Request(
        "POST",
        "https://example.test/v1/responses?trace=yes",
        headers=[
            ("authorization", "Bearer secret-token"),
            ("x-debug", "first"),
            ("x-debug", "second"),
            ("content-type", "application/json"),
        ],
        content=json.dumps({"model": "demo", "input": "hello"}).encode(),
    )
    recorder.on_request(request)
    response = httpx2.Response(
        HTTP_OK,
        headers={"content-type": "application/json", "set-cookie": "session=secret"},
        content=json.dumps({"id": "resp_123", "output": []}).encode(),
        request=request,
    )

    recorder.on_response(response)

    exchange = recorder.exchanges[0]
    assert exchange["request"]["url"].endswith("/v1/responses?trace=yes")
    assert exchange["request"]["body"]["value"] == {"model": "demo", "input": "hello"}
    assert ["x-debug", "first"] in exchange["request"]["headers"]
    assert ["x-debug", "second"] in exchange["request"]["headers"]
    assert ["authorization", "<redacted>"] in exchange["request"]["headers"]
    assert exchange["response"]["status"] == HTTP_OK
    assert exchange["response"]["body"]["value"]["id"] == "resp_123"
    assert ["set-cookie", "<redacted>"] in exchange["response"]["headers"]


def test_recorder_preserves_complete_sse_body() -> None:
    """Streaming event payload and ordering remain available for debugging."""
    recorder = WireRecorder()
    request = httpx2.Request("POST", "https://example.test/v1/responses", content=b"{}")
    recorder.on_request(request)
    stream = 'event: response.created\ndata: {"type":"response.created"}\n\n'
    response = httpx2.Response(
        HTTP_OK,
        headers={"content-type": "text/event-stream"},
        content=stream.encode(),
        request=request,
    )

    recorder.on_response(response)

    assert recorder.exchanges[0]["response"]["body"] == {
        "encoding": "text",
        "value": stream,
    }


def test_recorder_buffers_streamed_upload_without_consuming_it() -> None:
    """Multipart-style streamed request bodies remain recordable and sendable."""
    recorder = WireRecorder()
    request = httpx2.Request(
        "POST",
        "https://example.test/v1/files",
        headers={"content-type": "multipart/form-data; boundary=test"},
        content=iter([b"--test\r\n", b"fixture\r\n--test--\r\n"]),
    )

    recorder.on_request(request)

    expected = b"--test\r\nfixture\r\n--test--\r\n"
    assert request.content == expected
    assert request.read() == expected
    assert recorder.exchanges[0]["request"]["body"] == {
        "encoding": "base64",
        "value": "LS10ZXN0DQpmaXh0dXJlDQotLXRlc3QtLQ0K",
    }
