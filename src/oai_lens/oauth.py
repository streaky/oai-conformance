"""Reuse a local Codex ChatGPT login for reference capture."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CodexCredentials:
    """Ephemeral credentials needed for ChatGPT Codex API requests."""

    access_token: str
    account_id: str


def _codex_home() -> Path:
    """Resolve Codex's documented credential directory."""
    configured = os.environ.get("CODEX_HOME")
    return Path(configured).expanduser() if configured else Path.home() / ".codex"


def _refresh_codex_login(executable: str) -> None:
    """Ask Codex to refresh its own managed OAuth tokens over app-server RPC."""
    messages = (
        {
            "method": "initialize",
            "id": 0,
            "params": {
                "clientInfo": {
                    "name": "oai_lens",
                    "title": "OAI Lens",
                    "version": "0.1.0",
                }
            },
        },
        {"method": "initialized", "params": {}},
        {"method": "account/read", "id": 1, "params": {"refreshToken": True}},
    )
    request = "".join(json.dumps(message) + "\n" for message in messages)
    process = subprocess.run(  # noqa: S603 - executable is resolved with shutil.which
        [executable, "app-server"],
        input=request,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    responses = _json_lines(process.stdout)
    account_response = next((item for item in responses if item.get("id") == 1), None)
    if process.returncode != 0 or account_response is None or "error" in account_response:
        detail = "Codex app-server did not return an account"
        if account_response and "error" in account_response:
            detail = str(account_response["error"].get("message", detail))
        raise ValueError(f"could not refresh Codex OAuth login: {detail}")
    account = account_response.get("result", {}).get("account")
    if not isinstance(account, dict) or account.get("type") != "chatgpt":
        raise ValueError("Codex is not logged in with ChatGPT; run `codex login` first")


def _json_lines(output: str) -> list[dict[str, Any]]:
    """Decode JSON-RPC responses while ignoring non-protocol output."""
    responses: list[dict[str, Any]] = []
    for line in output.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            responses.append(value)
    return responses


def load_codex_credentials() -> CodexCredentials:
    """Refresh Codex login and load its tokens without copying or persisting them."""
    executable = shutil.which("codex")
    if executable is None:
        raise ValueError(
            "Codex CLI is required for OAuth capture; install it and run `codex login`"
        )
    _refresh_codex_login(executable)
    auth_path = _codex_home() / "auth.json"
    try:
        document = json.loads(auth_path.read_text(encoding="utf-8"))
        tokens = document["tokens"]
        access_token = tokens["access_token"]
        account_id = tokens["account_id"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"could not read Codex OAuth credentials from {auth_path}") from error
    if not isinstance(access_token, str) or not access_token:
        raise ValueError("Codex OAuth access token is missing")
    if not isinstance(account_id, str) or not account_id:
        raise ValueError("Codex OAuth account id is missing")
    return CodexCredentials(access_token=access_token, account_id=account_id)
