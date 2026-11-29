"""Command-line entry point for OAI Lens."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from oai_lens.config import AppConfig, load_config
from oai_lens.oauth import login_codex
from oai_lens.reference import load_reference, prepare_reference_path, write_reference
from oai_lens.report import render_text, write_json
from oai_lens.runner import run

if TYPE_CHECKING:
    from oai_lens.config import CaptureConfig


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


def _capture_config(config: AppConfig, capture: CaptureConfig, api_key: str) -> AppConfig:
    """Force capture traffic to the public OpenAI API."""
    document = config.model_dump(mode="python")
    document["target"] = {
        "base_url": "https://api.openai.com/v1",
        "model": capture.model,
        "api_key": api_key,
        "timeout_seconds": config.target.timeout_seconds,
        "service_tier": capture.service_tier,
    }
    return AppConfig.model_validate(document)


def _capture_api_key() -> str:
    """Require the public OpenAI API key without falling back to other credentials."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for API-key capture")
    return api_key


def _print_progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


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
            capture = config.capture
            if capture is None:
                raise ValueError("capture.model must be configured")
            prepare_reference_path(arguments.output)
            capture_config = _capture_config(config, capture, _capture_api_key())
            report = run(capture_config, progress=_print_progress)
            print(render_text(report))
            write_reference(arguments.output, report)
            print(f"\nReference created: {arguments.output}")
            return 0
        reference = load_reference(config.reference) if config.reference else None
        report = run(config, reference, progress=_print_progress)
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
