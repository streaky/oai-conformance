"""Load and validate OAI Lens YAML configuration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator


class TargetConfig(BaseModel):
    """Connection details for the candidate API."""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    model: str
    api_key: SecretStr | None = None
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=30, gt=0)
    service_tier: Literal["auto", "default", "flex", "priority"] | None = None

    @model_validator(mode="after")
    def reject_ambiguous_credentials(self) -> TargetConfig:
        """Require only one credential source."""
        if self.api_key is not None and self.api_key_env is not None:
            raise ValueError("set only one of target.api_key and target.api_key_env")
        return self

    def resolved_api_key(self) -> str:
        """Resolve a key without persisting environment contents in the model."""
        if self.api_key is not None:
            return self.api_key.get_secret_value()
        if self.api_key_env is not None:
            try:
                return os.environ[self.api_key_env]
            except KeyError as error:
                raise ValueError(f"environment variable {self.api_key_env!r} is not set") from error
        return "not-required"


class CaptureConfig(BaseModel):
    """Authentication and model used for live reference capture."""

    model_config = ConfigDict(extra="forbid")

    auth: Literal["auto", "api_key", "codex_oauth"] = "auto"
    model: str
    service_tier: Literal["auto", "default", "flex", "priority"] = "flex"


class OutputConfig(BaseModel):
    """Report destination and console format."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["text", "json"] = "text"
    report: Path = Path("reports/report.json")


class AppConfig(BaseModel):
    """Top-level application configuration."""

    model_config = ConfigDict(extra="forbid")

    target: TargetConfig
    capture: CaptureConfig | None = None
    output: OutputConfig = OutputConfig()
    reference: Path | None = None


def load_config(path: Path) -> AppConfig:
    """Parse a YAML configuration file with actionable validation errors."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read configuration {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML in {path}: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"configuration {path} must contain a YAML mapping")
    try:
        return AppConfig.model_validate(document)
    except ValidationError as error:
        raise ValueError(f"invalid configuration {path}:\n{error}") from error
