"""Command-line entry point for OAI Lens."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from openai import OpenAI

from oai_lens.codex_translate import CodexTransport
from oai_lens.config import AppConfig, load_config
from oai_lens.oauth import load_codex_credentials, login_codex
from oai_lens.probes import PROBES
from oai_lens.reference import load_reference, prepare_reference_path, write_reference
from oai_lens.report import render_text, write_json
from oai_lens.runner import run


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oai-lens", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("test", help="test a candidate API")
    login = subparsers.add_parser("login", help="sign in with a ChatGPT subscription")
    login.add_argument(
        "--no-browser",
        action="store_true",
        help="print the login URL without trying to open a browser",
    )
    capture = subparsers.add_parser("capture", help="capture an immutable OpenAI reference")
    capture.add_argument("--output", type=Path, required=True)
    return parser


def _capture_config(config: AppConfig, base_url: str, api_key: str) -> AppConfig:
    """Force capture traffic to a reference endpoint with ephemeral credentials."""
    if config.capture is None:
        raise ValueError("capture.model and capture.auth must be configured")
    document = config.model_dump(mode="python")
    document["target"] = {
        "base_url": base_url,
        "model": config.capture.model,
        "api_key": api_key,
        "timeout_seconds": config.target.timeout_seconds,
        "service_tier": config.capture.service_tier,
    }
    return AppConfig.model_validate(document)


def _capture_auth(mode: str) -> tuple[str, str, dict[str, str] | None]:
    """Resolve API-key or Codex-managed OAuth authentication."""
    selected = "api_key" if mode == "auto" and "OPENAI_API_KEY" in os.environ else mode
    if selected == "api_key":
        try:
            api_key = os.environ["OPENAI_API_KEY"]
        except KeyError as error:
            raise ValueError("OPENAI_API_KEY is required for API-key capture") from error
        return "https://api.openai.com/v1", api_key, None
    credentials = load_codex_credentials()
    return (
        "https://chatgpt.com/backend-api/codex",
        credentials.access_token,
        {"ChatGPT-Account-ID": credentials.account_id},
    )


def execute(argv: list[str] | None = None) -> int:
    """Execute the CLI and return a process exit code."""
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "login":
            credentials = login_codex(open_browser=not arguments.no_browser)
            print(f"ChatGPT OAuth login saved for account {credentials.account_id}")
            return 0
        config = load_config(arguments.config)
        if arguments.command == "capture":
            if config.capture is None:
                raise ValueError("capture.model and capture.auth must be configured")
            prepare_reference_path(arguments.output)
            base_url, api_key, headers = _capture_auth(config.capture.auth)
            oauth_capture = config.capture.auth == "codex_oauth" or (
                config.capture.auth == "auto" and "OPENAI_API_KEY" not in os.environ
            )
            if oauth_capture:
                upstream = OpenAI(base_url=base_url, api_key=api_key, default_headers=headers)
                try:
                    report = run(
                        _capture_config(config, "https://api.openai.com/v1", "translated"),
                        probes=PROBES,
                        transport=CodexTransport(upstream),
                        profile="codex_translated",
                    )
                finally:
                    upstream.close()
            else:
                report = run(_capture_config(config, base_url, api_key))
            print(render_text(report))
            write_reference(arguments.output, report)
            print(f"\nReference created: {arguments.output}")
            return 0
        reference = load_reference(config.reference) if config.reference else None
        report = run(config, reference)
        write_json(report, config.output.report)
        if config.output.format == "json":
            print(config.output.report.read_text(encoding="utf-8"), end="")
        else:
            print(render_text(report))
            print(f"\nReport: {config.output.report}")
        return int(report.failed)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def main() -> None:
    """Console-script wrapper."""
    raise SystemExit(execute())


if __name__ == "__main__":
    main()
