"""Capture debuggable HTTP request and response data without credentials."""

from __future__ import annotations

import base64
import json
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx2

_SENSITIVE_HEADERS = {
    "authorization",
    "cookie",
    "openai-api-key",
    "proxy-authorization",
    "set-cookie",
    "x-api-key",
}


class WireRecorder:
    """Record each SDK HTTP exchange, including retry attempts and SSE bodies."""

    def __init__(self) -> None:
        """Initialize empty ordered exchange storage."""
        self.exchanges: list[dict[str, Any]] = []
        self._pending: dict[int, tuple[int, float]] = {}

    def on_request(self, request: httpx2.Request) -> None:
        """Buffer and record a fully prepared outbound request."""
        content = request.read()
        exchange = {
            "sequence": len(self.exchanges) + 1,
            "request": {
                "method": request.method,
                "url": str(request.url),
                "headers": _headers(request.headers),
                "body": _body(content, request.headers.get("content-type")),
            },
            "response": None,
        }
        self.exchanges.append(exchange)
        self._pending[id(request)] = (len(self.exchanges) - 1, time.perf_counter())

    def on_response(self, response: httpx2.Response) -> None:
        """Read and record an inbound response before the SDK consumes it."""
        content = response.read()
        pending = self._pending.pop(id(response.request), None)
        if pending is None:
            index = len(self.exchanges)
            started = time.perf_counter()
            self.exchanges.append(
                {
                    "sequence": index + 1,
                    "request": {
                        "method": response.request.method,
                        "url": str(response.request.url),
                        "headers": _headers(response.request.headers),
                        "body": _body(
                            response.request.content,
                            response.request.headers.get("content-type"),
                        ),
                    },
                    "response": None,
                }
            )
        else:
            index, started = pending
        self.exchanges[index]["response"] = {
            "status": response.status_code,
            "headers": _headers(response.headers),
            "body": _body(content, response.headers.get("content-type")),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        }


def _headers(headers: httpx2.Headers) -> list[list[str]]:
    """Preserve header order and duplicates while removing credentials."""
    return [
        [name, "<redacted>" if name.lower() in _SENSITIVE_HEADERS else value]
        for name, value in headers.multi_items()
    ]


def _body(content: bytes, content_type: str | None) -> dict[str, Any]:
    """Represent JSON, text, and binary bodies without dropping bytes."""
    if not content:
        return {"encoding": "empty", "value": None}
    media_type = (content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            return {"encoding": "json", "value": json.loads(content)}
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
    if media_type.startswith("text/") or media_type in {
        "application/x-ndjson",
        "application/json-seq",
    }:
        try:
            return {"encoding": "text", "value": content.decode("utf-8")}
        except UnicodeDecodeError:
            pass
    return {"encoding": "base64", "value": base64.b64encode(content).decode("ascii")}
