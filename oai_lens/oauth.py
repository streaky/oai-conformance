"""Standalone ChatGPT OAuth for local and headless reference capture."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import urllib.parse
import webbrowser
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx2

# Public OAuth application identifier used by Codex clients; this is not a client secret.
_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
_AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
_TOKEN_URL = "https://auth.openai.com/oauth/token"
_REDIRECT_URI = "http://localhost:1455/auth/callback"
_SCOPE = "openid profile email offline_access api.connectors.read api.connectors.invoke"
_AUTH_CLAIM = "https://api.openai.com/auth"


@dataclass(frozen=True)
class CodexCredentials:
    """Credentials needed for ChatGPT Codex API requests."""

    access_token: str
    account_id: str
    refresh_token: str | None = None
    expires_at: int | None = None


def _auth_path() -> Path:
    """Return the private oai-lens credential path."""
    configured = os.environ.get("OAI_LENS_AUTH_FILE")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".config" / "oai-lens" / "auth.json"


def _base64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _account_id(access_token: str) -> str:
    """Extract the ChatGPT workspace identifier from an access-token JWT."""
    try:
        payload = access_token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        document = json.loads(base64.urlsafe_b64decode(payload))
        account_id = document[_AUTH_CLAIM]["chatgpt_account_id"]
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("OAuth token does not contain a ChatGPT account id") from error
    if not isinstance(account_id, str) or not account_id:
        raise ValueError("OAuth token does not contain a ChatGPT account id")
    return account_id


def _credentials_from_token_response(document: dict[str, Any]) -> CodexCredentials:
    access_token = document.get("access_token")
    refresh_token = document.get("refresh_token")
    expires_in = document.get("expires_in")
    if not isinstance(access_token, str) or not access_token:
        raise ValueError("OAuth token response is missing an access token")
    if refresh_token is not None and not isinstance(refresh_token, str):
        raise ValueError("OAuth token response contains an invalid refresh token")
    expires_at = (
        int(time.time()) + int(expires_in) if isinstance(expires_in, (int, float)) else None
    )
    return CodexCredentials(
        access_token=access_token,
        account_id=_account_id(access_token),
        refresh_token=refresh_token,
        expires_at=expires_at,
    )


def _token_request(data: dict[str, str]) -> dict[str, Any]:
    try:
        response = httpx2.post(_TOKEN_URL, data=data, timeout=30)
        response.raise_for_status()
        document = response.json()
    except (httpx2.HTTPError, json.JSONDecodeError) as error:
        raise ValueError(f"OpenAI OAuth token exchange failed: {error}") from error
    if not isinstance(document, dict):
        raise TypeError("OpenAI OAuth token endpoint returned an invalid response")
    return document


def _save_credentials(credentials: CodexCredentials) -> None:
    path = _auth_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(credentials), indent=2) + "\n", encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(path)


def login_codex(*, open_browser: bool = True) -> CodexCredentials:
    """Run a pasteable PKCE login suitable for local or remote terminals."""
    verifier = _base64url(secrets.token_bytes(64))
    challenge = _base64url(hashlib.sha256(verifier.encode("ascii")).digest())
    state = secrets.token_urlsafe(24)
    query = urllib.parse.urlencode(
        {
            "response_type": "code",
            "client_id": _CLIENT_ID,
            "redirect_uri": _REDIRECT_URI,
            "scope": _SCOPE,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "id_token_add_organizations": "true",
            "codex_cli_simplified_flow": "true",
            "originator": "codex_cli_rs",
        }
    )
    url = f"{_AUTHORIZE_URL}?{query}"
    print("Open this URL in a browser and finish signing in:\n")
    print(url)
    print(
        "\nAfter the browser redirects to localhost (the page may not load), "
        "copy the complete URL from its address bar and paste it here."
    )
    if open_browser:
        webbrowser.open(url)
    callback = input("Callback URL: ").strip()
    parsed = urllib.parse.urlparse(callback)
    parameters = urllib.parse.parse_qs(parsed.query)
    if parameters.get("state", [None])[0] != state:
        raise ValueError("OAuth callback state did not match; restart login")
    code = parameters.get("code", [None])[0]
    if not code:
        detail = parameters.get("error_description", parameters.get("error", [None]))[0]
        raise ValueError(
            f"OAuth callback did not contain an authorization code: {detail or 'invalid URL'}"
        )
    credentials = _credentials_from_token_response(
        _token_request(
            {
                "grant_type": "authorization_code",
                "client_id": _CLIENT_ID,
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": _REDIRECT_URI,
            }
        )
    )
    if not credentials.refresh_token:
        raise ValueError("OpenAI OAuth login did not return a refresh token")
    _save_credentials(credentials)
    return credentials


def load_codex_credentials() -> CodexCredentials:
    """Load and refresh credentials created by :func:`login_codex`."""
    path = _auth_path()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        credentials = CodexCredentials(**document)
    except (OSError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"ChatGPT OAuth login not found; run `oai-lens login` ({path})") from error
    if credentials.expires_at is None or credentials.expires_at > int(time.time()) + 60:
        return credentials
    if not credentials.refresh_token:
        raise ValueError("ChatGPT OAuth login expired; run `oai-lens login` again")
    refreshed = _credentials_from_token_response(
        _token_request(
            {
                "grant_type": "refresh_token",
                "client_id": _CLIENT_ID,
                "refresh_token": credentials.refresh_token,
            }
        )
    )
    if not refreshed.refresh_token:
        refreshed = CodexCredentials(
            access_token=refreshed.access_token,
            account_id=refreshed.account_id,
            refresh_token=credentials.refresh_token,
            expires_at=refreshed.expires_at,
        )
    _save_credentials(refreshed)
    return refreshed
