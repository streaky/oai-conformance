# OAI Lens

OAI Lens is a small, container-first black-box conformance runner for servers that claim compatibility with the OpenAI API. It uses the unmodified official OpenAI Python SDK and reports each API area separately rather than inventing a compatibility percentage.

This is the first usable version of the project outlined in [`docs/outline.md`](docs/outline.md). The name reflects its purpose: inspecting externally observable API behavior without assuming anything about the implementation behind the endpoint.

## Run in Docker

Copy the example configuration and edit the target and model:

```console
cp config.example.yaml config.yaml
make target
```

The machine-readable report is written to `reports/report.json`. `host.docker.internal` is mapped to the Docker host by Compose, so the example configuration can reach a locally running API server. Every probe runs on every invocation, and the process exits nonzero if any probe fails.

Both `make target` and `make capture` show each probe on stderr as it starts,
then print its pass/fail status and elapsed time. JSON report output stays on stdout.

The JSON report includes an ordered `exchanges` array containing every prepared SDK
request and received response, including retries, URLs, duplicate headers, status
codes, complete JSON bodies, complete SSE streams, and elapsed time. Text bodies are
stored as UTF-8; other bodies are losslessly base64-encoded. Authentication,
cookies, and API-key headers are always replaced with `<redacted>`.

To run a prebuilt image without Compose:

```console
docker build -t oai-lens .
docker run --rm \
  --add-host host.docker.internal:host-gateway \
  -v "$PWD/config.yaml:/config/config.yaml:ro" \
  -v "$PWD/reports:/output" \
  -v "$PWD/references:/references:ro" \
  oai-lens
```

Candidate credentials are independent from OpenAI credentials. Set `target.api_key_env` in YAML and pass that environment variable into the container when authentication is needed. Do not put secrets directly in committed configuration.

## `config.yaml`

Configuration is strict: unknown keys are errors. See [`config.example.yaml`](config.example.yaml) for every current setting. Every invocation runs all v1 suites:

- `responses`: core calls, strict structured parsing, stateless output-item replay,
  deliberate incomplete responses, and repeated longer-context/cache accounting;
- `streaming`: text and function-argument deltas, ordered item lifecycle events,
  terminal states, and usage;
- `tools`: single and multiple function continuation, web search, hosted
  shell/container execution, generated JavaScript execution, and file search cleanup;
- `vision`: repository-owned image fixtures sent as data URLs, remote URLs, uploaded
  file IDs, and mixed multi-image input;
- `errors`: invalid prior-response IDs and invalid strict tool schemas, including SDK
  exception and wire-envelope observations;
- `chat`: messages, strict structured parsing, streaming, and repeated longer context.

Every ordinary call targets only `target.base_url`. Live OpenAI access is used exclusively by `capture`.

## Capture an OpenAI reference

Capture uses `OPENAI_API_KEY` and a model configured independently of the candidate:

```yaml
capture:
  model: gpt-5.6-luna
  # Captures are not latency-sensitive.
  service_tier: flex
```

Both Make targets build and run the repository's Dockerfile through Compose. Set
`OPENAI_API_KEY` in the project's `.env` file or export it in your shell. Only
`make capture` forwards it to the container.

```console
make capture
```

API-key capture sends the complete corpus directly to `https://api.openai.com/v1`.
It uses the configured processing tier; the example and default are `flex` because
reference capture is not latency-sensitive. Hosted-tool probes may create temporary
files, vector stores, and containers; corpus-owned file and vector-store resources
are deleted before the probe returns, including after response failures.

References are labeled `"profile": "openai_api"`. Target runs reject snapshots
without that profile, including historical translated captures.
The November 29 snapshot was captured with SDK 3.60.0. When upgrading the SDK,
distinguish client request or parsing changes from candidate behavior; if the
requests change, capture a new dated baseline rather than replacing a published one.

The default host output is `references/openai/YYYY-MM-DD.json`. To write elsewhere,
set `CAPTURE_OUTPUT` to a host file path. Make creates its parent directory and
bind-mounts it at `/output`; the container writes as your UID and GID. Existing
snapshots are never overwritten, and failed probes do not produce a partial reference.

For comparison, mount a reference read-only and set `reference` in `config.yaml`.
Normal target runs require neither OpenAI credentials nor network access to OpenAI.
Normalized IDs and timestamps are replaced while meaningful structure, ordering,
event types, statuses, and content remain reviewable.

## Development with uv

`uv` creates and manages the repository-local `.venv`; no manual `python -m venv` step is needed:

```console
uv sync --locked
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run pylint oai_lens tests
```

Both Ruff and Pylint are required quality gates. Ruff enables its full rule set, with only incompatible formatter rules and narrowly justified per-file exceptions. Pylint retains its defaults except for duplicate-code warnings on deliberately independent probe payloads.

`make target` measures the candidate, not just the runner. A candidate with known
conformance gaps is expected to exit nonzero; a green run against it is not a
merge requirement. To investigate a regression, compare individual probe outcomes
rather than the overall exit code.

For a host run, set `target.base_url` to the candidate's host address and use host
paths in the config (e.g. `output.report: reports/report.json` and
`reference: references/openai/2026-11-29.json`). Then run:

```console
uv run oai-lens --config config.yaml test
```

## Current scope

The corpus currently contains twenty-two independently reported SDK-level probes spanning
core Responses and Chat Completions, strict structured output parsing, text and tool-call
streaming, incomplete responses, stateless reasoning/output-item replay, single and
multiple function continuation, negative error protocol behavior, hosted
web/container/file tools, generated JavaScript execution, and vision transport variants.
Reports preserve complete usage-detail schemas and derive non-negative, total-consistency,
detail-bound, and cached-token-ratio observations without requiring candidate token counts
to exactly equal OpenAI's tokenizer-dependent counts. Bulky text and binary inputs live in
`oai_lens/fixtures/`. The solid-red swatch is 512×512 because the earlier 32×32
image elicited unrelated color lists; the probe still requires recognition of red.

Only the public OpenAI API suite is runnable. A separate module is reserved for a
future native Codex suite; no Codex requests are translated into OpenAI requests.

`uv run oai-lens login` remains available for Codex OAuth. It prints an authorization
URL and accepts the complete localhost callback URL, including when logging in from
a remote terminal (`--no-browser`). Credentials are stored with mode `0600` at
`${OAI_LENS_AUTH_FILE:-~/.config/oai-lens/auth.json}`. Neither `test` nor `capture`
reads these credentials. Login and refresh are retained for the future native
Codex suite; there is no need to log in to run the public API suite.
