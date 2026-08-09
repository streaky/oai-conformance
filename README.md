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
  oai-lens
```

Candidate credentials are independent from OpenAI credentials. Set `target.api_key_env` in YAML and pass that environment variable into the container when authentication is needed. Do not put secrets directly in committed configuration.

## `config.yaml`

Configuration is strict: unknown keys are errors. See [`config.example.yaml`](config.example.yaml) for every current setting. Every invocation runs all v1 suites:

- `responses`: simple text and message-style Responses API calls;
- `streaming`: Responses SSE lifecycle, deltas, and terminal state;
- `tools`: forced function call plus result/continuation lifecycle;
- `vision`: deterministic data-URL image input and concept assertion;
- `chat`: Chat Completions messages and streaming lifecycle.

Every ordinary call targets only `target.base_url`. Live OpenAI access is used exclusively by `capture`.

## Capture an OpenAI reference

The reference authentication method and model are configured independently from the
candidate target:

```yaml
capture:
  # auto, api_key, or codex_oauth
  auth: auto
  model: gpt-5.2-codex
```

The `capture` target runs locally through the uv-managed environment because Codex
OAuth credentials remain on the host. `auto` uses `OPENAI_API_KEY` when it is set,
then falls back to the existing Codex ChatGPT login:

```console
# OpenAI Platform API key with capture.auth: auto or api_key
OPENAI_API_KEY=... make capture

# ChatGPT Plus/Pro/Codex subscription with capture.auth: auto or codex_oauth
codex login
make capture
```

API-key capture uses `https://api.openai.com/v1`.
Codex capture asks `codex app-server` to refresh its managed OAuth token, reads the
token from `${CODEX_HOME:-~/.codex}/auth.json`, and calls
`https://chatgpt.com/backend-api/codex` with the required account header. Access
and refresh tokens are never written to reports, references, command arguments, or
logs. The Codex CLI must be installed on the host.

The default output is `references/openai/YYYY-MM-DD.json`; override it with
`CAPTURE_OUTPUT=path`. Published snapshots are immutable, and capture refuses to
write a partial reference if any probe fails.

For comparison, mount a reference read-only and set `reference` in `config.yaml`.
Normal target runs require neither OpenAI credentials nor network access to OpenAI.
Normalized IDs and timestamps are replaced while meaningful structure, ordering,
event types, statuses, and content remain reviewable.

## Development with uv

`uv` creates and manages the repository-local `.venv`; no manual `python -m venv` step is needed:

```console
uv sync --frozen
uv run pytest
uv run ruff format --check .
uv run ruff check .
uv run pylint src/oai_lens tests
```

Both Ruff and Pylint are required quality gates. Ruff enables its full rule set, with only incompatible formatter rules and narrowly justified per-file exceptions. Pylint retains its defaults except for duplicate-code warnings on deliberately independent probe payloads.

The equivalent local target command is:

```console
uv run oai-lens --config config.yaml test
```

## Current scope

This first version provides the core execution model, seven SDK-level probes that always run, deterministic normalization, immutable capture, offline comparison metadata, text output, JSON reports, and a non-root container. The corpus is intentionally small and universal. Future probes should encode externally observable contracts found in real implementations, not implementation-specific assumptions.
