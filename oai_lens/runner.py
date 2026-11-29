"""Execute probes and classify candidate outcomes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

import httpx
from openai import OpenAI

from oai_lens.normalize import normalize
from oai_lens.suites.openai_api import PROBES, Probe
from oai_lens.wire import WireRecorder

if TYPE_CHECKING:
    from oai_lens.config import AppConfig

Status = Literal["pass", "fail"]


@dataclass(frozen=True)
class ProbeResult:
    """Serializable result of one probe."""

    name: str
    suite: str
    status: Status
    observation: dict[str, Any] | None = None
    error: str | None = None
    reference_match: bool | None = None


@dataclass(frozen=True)
class RunReport:
    """Complete report for one candidate run."""

    version: int
    generated_at: str
    target: dict[str, str]
    reference: str | None
    results: list[ProbeResult]
    profile: str = "openai_api"
    exchanges: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @property
    def failed(self) -> bool:
        """Return whether any conformance contract failed."""
        return any(result.status == "fail" for result in self.results)


def _run_probe(client: OpenAI, config: AppConfig, probe: Probe) -> ProbeResult:
    try:
        observation = normalize(probe.run(client, config))
    except Exception as error:  # noqa: BLE001 - a malformed server response may crash the SDK
        return ProbeResult(
            probe.name, probe.suite, "fail", error=f"{type(error).__name__}: {error}"
        )
    return ProbeResult(probe.name, probe.suite, "pass", observation=observation)


def run(  # noqa: PLR0913 - optional execution adapters keep the ordinary path simple
    config: AppConfig,
    reference: dict[str, Any] | None = None,
    default_headers: dict[str, str] | None = None,
    probes: tuple[Probe, ...] | None = None,
    transport: httpx.BaseTransport | None = None,
    profile: str = "openai_api",
) -> RunReport:
    """Run every registered probe against a configured target."""
    recorder = WireRecorder()
    http_client = httpx.Client(
        event_hooks={
            "request": [recorder.on_request],
            "response": [recorder.on_response],
        },
        transport=transport,
    )
    client = OpenAI(
        base_url=config.target.base_url,
        api_key=config.target.resolved_api_key(),
        timeout=config.target.timeout_seconds,
        default_headers=default_headers,
        http_client=http_client,
    )
    selected_probes = PROBES if probes is None else probes
    try:
        results = [_run_probe(client, config, probe) for probe in selected_probes]
    finally:
        client.close()
    if reference is not None:
        expected = reference.get("observations", {})
        compared: list[ProbeResult] = []
        for result in results:
            result_data = asdict(result)
            result_data["reference_match"] = (
                expected.get(result.name) == result.observation
                if result.status == "pass" and result.name in expected
                else None
            )
            compared.append(ProbeResult(**result_data))
        results = compared
    return RunReport(
        version=1,
        generated_at=datetime.now(UTC).isoformat(),
        target={"base_url": config.target.base_url, "model": config.target.model},
        reference=str(config.reference) if config.reference else None,
        results=results,
        profile=profile,
        exchanges=recorder.exchanges,
    )
