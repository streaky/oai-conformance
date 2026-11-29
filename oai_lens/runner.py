"""Execute probes and classify candidate outcomes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from openai import DefaultHttpxClient, OpenAI

from oai_lens.normalize import normalize
from oai_lens.suites.openai_api import PROBES, Probe
from oai_lens.wire import WireRecorder

if TYPE_CHECKING:
    from collections.abc import Callable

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
    # Record unexpected probe or SDK errors without aborting the remaining probes.
    except Exception as error:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        return ProbeResult(
            probe.name, probe.suite, "fail", error=f"{type(error).__name__}: {error}"
        )
    return ProbeResult(probe.name, probe.suite, "pass", observation=observation)


def run(
    config: AppConfig,
    reference: dict[str, Any] | None = None,
    *,
    progress: Callable[[str], None] | None = None,
) -> RunReport:
    """Run every registered probe, optionally reporting start and completion messages."""
    recorder = WireRecorder()
    http_client = DefaultHttpxClient(
        event_hooks={
            "request": [recorder.on_request],
            "response": [recorder.on_response],
        },
    )
    client = OpenAI(
        base_url=config.target.base_url,
        api_key=config.target.resolved_api_key(),
        timeout=config.target.timeout_seconds,
        http_client=http_client,
    )
    try:
        results = []
        for index, probe in enumerate(PROBES, start=1):
            if progress is not None:
                label = f"[{index}/{len(PROBES)}] {probe.name}"
                progress(f"{label}: running")
                start = monotonic()
            result = _run_probe(client, config, probe)
            if progress is not None:
                progress(f"{label}: {result.status} ({monotonic() - start:.1f}s)")
            results.append(result)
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
        exchanges=recorder.exchanges,
    )
