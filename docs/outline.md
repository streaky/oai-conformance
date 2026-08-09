# OpenAI API Conformance Framework — Project Outline

## 1. Purpose

Build a small, universal black-box test framework for measuring how closely a server implements the externally observable behaviour of the OpenAI API.

The framework is intended for any server, gateway, proxy or inference runtime claiming OpenAI API compatibility.

The initial focus is deliberately narrow:

- Responses API
- Responses streaming
- tools / function calling
- vision / multimodal input
- basic Chat Completions compatibility

The framework should remain fast, inexpensive and simple enough to run frequently during development.

Its purpose is not to answer:

> Is this server OpenAI compatible?

but:

> Which OpenAI API behaviours does this server implement correctly, and where does it differ?

---

## 2. Core Principles

### Black-box testing

The candidate server is treated entirely as an external API endpoint.

Tests should require only:

- base URL
- model name
- optional authentication

No implementation-specific hooks should be required.

### Official SDK first

Where practical, tests should exercise the server through the unmodified official OpenAI Python SDK.

For example:

```python
client = OpenAI(
    base_url=target_url,
    api_key=token,
)
```

Raw HTTP tests may additionally be used when transport or wire-level behaviour itself is under test.

### Behaviour over implementation

The framework tests observable API behaviour.

It should not care whether a server:

- translates Responses internally into Chat Completions;
- uses llama.cpp;
- uses vLLM;
- persists state in a database;
- reconstructs requests from another representation;
- implements tools using a different internal mechanism.

Only externally observable compatibility matters.

### Universal by design

The framework must not be designed around Cusco, llama.cpp, Ollama or any other specific implementation.

Implementation-specific launch/configuration helpers may be added later, but the conformance corpus itself must remain universal.

---

## 3. Reference Behaviour

The framework should support capturing OpenAI's own observable API behaviour and using that capture as a comparison source.

The basic model is:

```text
OpenAI API
    │
    │ occasional capture
    ▼
reference set
    │
    ├───────────────┐
    ▼               ▼
expected        candidate server
behaviour
    └────── compare ──────┘
```

Normal candidate testing must not require live access to OpenAI.

### Compatibility profiles

The mature framework should fully support two deliberately distinct targets:

- the classic public OpenAI API used with platform API models;
- the ChatGPT subscription-backed Codex protocol used by Codex clients and models.

These are compatibility profiles, not authentication aliases. They may differ in
accepted request fields, streaming requirements, endpoint availability, continuation
semantics, and observable response events. Candidate testing should therefore require
or select an explicit profile and run that profile's corpus against its matching
reference behaviour.

The framework must not blur the profiles into a lowest-common-denominator definition
of “OpenAI compatible.” Reports and reference metadata should identify the selected
profile, and a server should be independently testable for classic OpenAI API
compatibility, subscription Codex compatibility, or both. Translation may be used to
capture or bridge behaviour, but translated observations must retain distinct
provenance and must not be presented as native wire behaviour.

---

## 4. Reference Capture

Provide a maintainer-oriented command which runs the test corpus against the live OpenAI API and records a normalized reference set.

For example:

```bash
oai-conformance capture \
    --model gpt-5-mini
```

Reference capture is an occasional operation, not part of ordinary CI or normal framework execution.

A contributor may periodically:

1. authenticate to OpenAI;
2. run the capture;
3. inspect the resulting changes;
4. commit the new reference set;
5. open a PR.

Authentication is needed only for the capture operation.

It should not be persisted by the framework after capture.

---

## 5. Reference Sets

A reference set is a dated snapshot of OpenAI API behaviour.

For example:

```text
references/
  openai/
    2026-08-08/
      manifest.yaml
      responses/
      tools/
      vision/
      chat/
```

A reference set should record enough metadata to identify how it was produced.

For example:

```yaml
reference:
  provider: openai
  profile: openai_api
  captured_at: 2026-08-08T21:33:00Z

framework:
  version: 0.1.0
  corpus_revision: "..."

sdk:
  name: openai-python
  version: "..."

models:
  responses: ...
  vision: ...
```

### Reference immutability

Published reference sets are immutable snapshots.

An existing reference set must never be extended or regenerated in place.

If any of the following change:

- test corpus;
- framework behaviour;
- normalization rules;
- OpenAI SDK version;
- OpenAI reference model;
- observed OpenAI behaviour;

then a new reference set should be captured.

For example:

```text
2026-08-08
    ↓
new tool tests added
    ↓
new OpenAI capture
    ↓
2026-08-21
```

Do not retroactively add the new test observations to `2026-08-08`.

### Historical retention

Reference sets are immutable, but they do not need to accumulate indefinitely in the working tree.

A new reference set may replace the previously active set.

Git history already preserves earlier snapshots if someone later needs them.

The repository may therefore contain only the current reference set, or current plus previous if convenient.

The important invariant is:

> never modify an existing reference set; capture a new one.

---

## 6. Normalization

Reference capture should store protocol observations rather than blindly preserving complete responses.

Normalize nondeterministic data such as:

- IDs;
- timestamps;
- request identifiers;
- generated text where exact wording is irrelevant;
- model revision strings where appropriate;
- token counts where exact equality is not being tested.

Preserve meaningful behaviour such as:

- HTTP status;
- response object shape;
- field presence;
- item types;
- streaming event types;
- event ordering;
- tool-call lifecycle;
- error shape;
- state relationships.

The normalization process should be deterministic and reviewable.

A newly captured reference set should produce a meaningful Git diff.

---

## 7. Authentication

Keep authentication simple.

### OpenAI reference capture

Support at least:

- API key;
- ChatGPT / Codex OAuth where available.

OAuth or API credentials are used only while generating the reference set.

They must not be embedded in:

- reference files;
- logs intended for commit;
- generated reports;
- fixtures.

Any authentication state created by the framework for capture should be disposable.

### Candidate servers

Candidate authentication should be independent from OpenAI reference authentication.

v1 only needs simple mechanisms such as:

- no authentication;
- bearer token;
- OpenAI-style API key header.

Avoid building a large authentication abstraction unless real use cases require it.

---

## 8. v1 Test Scope

Keep v1 deliberately focused.

### 8.1 Responses — Core

Test basic `responses.create()` behaviour including:

- simple text input;
- message-style input;
- response object structure;
- output items;
- output text;
- status;
- usage structure;
- optional/default field behaviour;
- invalid requests;
- unknown models;
- unsupported parameters.

The official OpenAI SDK should successfully deserialize and consume candidate responses.

---

## 8.2 Responses — Streaming

Test:

```python
client.responses.create(..., stream=True)
```

Verify:

- valid SSE transport;
- SDK consumption;
- event types;
- event ordering;
- text deltas;
- output-item lifecycle;
- content-part lifecycle;
- terminal completion event;
- exactly one terminal state;
- streaming errors.

Prompts should request very short outputs.

---

## 8.3 Tools / Function Calling

This is a priority v1 area.

Cover:

- single function call;
- function name;
- JSON arguments;
- continuation after tool result;
- multiple available tools;
- forced tool selection where supported;
- tool-call IDs;
- multiple tool calls where practical;
- streaming tool calls;
- malformed tool results;
- unsupported tool definitions;
- correct item ordering.

Tests should distinguish between:

```text
request accepted
tool selected
tool call encoded correctly
tool result accepted
response continued correctly
```

A server should not receive full tool compatibility credit merely because it emits something resembling a tool-call object.

---

## 8.4 Vision

Vision is also a priority v1 area.

Include a tiny repository-owned set of synthetic image fixtures.

For example:

```text
red-square.png
blue-circle.jpg
abc123.png
two-shapes.png
```

Keep images small and visually unambiguous.

Tests should cover commonly supported image-input forms including:

- image URL;
- data/base64 form where applicable;
- text plus image;
- multiple content items;
- multiple images;
- image plus tool-capable request where useful;
- malformed image data;
- unsupported image source or format.

Vision tests should primarily measure API compatibility rather than model intelligence.

For example:

```yaml
expected_concepts:
  - red
  - square
```

is preferable to requiring one exact sentence.

---

## 8.5 Chat Completions

Provide a modest baseline suite for Chat Completions.

Cover:

- basic completion;
- system/user messages;
- streaming;
- basic tool calling;
- vision where supported;
- common errors.

Chat Completions should not dominate v1 development.

Responses is the primary target.

---

## 9. Test Categories

Tests should be identifiable as one of several categories.

### Structural

Verify response structure and field semantics.

### Behavioural

Verify interactions across multiple requests.

### Streaming

Verify transport and event lifecycle.

### Differential

Compare candidate observations against the current OpenAI reference set.

### Semantic

Use sparingly where behaviour depends on model interpretation, especially vision and tool selection.

Semantic assertions should tolerate reasonable model nondeterminism.

---

## 10. Complete Corpus Execution

Every normal run executes the complete conformance corpus.

Unsupported or missing behavior is recorded as a failed probe rather than filtered
through a user-declared capability matrix. The resulting report shows which API
areas pass and fail, so a server can still advertise its actual compatibility
without configuration changing the tested surface.

---

## 11. llama.cpp Prior Art

Review the existing llama.cpp server/OpenAI compatibility tests while developing the initial corpus.

They are useful prior art for:

- known compatibility cases;
- official SDK usage;
- streaming behaviour;
- bugs already discovered in a mature local inference server;
- useful edge cases.

However:

> reference the tests; do not copy them wholesale and do not derive the framework architecture from llama.cpp.

The goal is not to extract the llama.cpp test suite into a new repository.

Where an existing llama.cpp test reveals a useful generic OpenAI compatibility requirement, write an independent universal test expressing that behaviour.

The resulting test should be equally meaningful when run against:

```text
llama.cpp
Ollama
vLLM
LM Studio
LocalAI
LiteLLM
Cusco
hosted gateways
test doubles
other third-party servers
```

---

## 12. Reporting

Human-readable output should be compact.

Example:

```text
OpenAI API Conformance

Target: http://localhost:8080/v1
Reference: OpenAI 2026-08-08
Model: local-model

Responses Core          18 / 18   PASS
Responses Streaming     14 / 15   FAIL
Tools                    11 / 12   FAIL
Vision                    8 /  8   PASS
Chat Completions         10 / 10   PASS

Failures:

responses.streaming.tool_arguments
  Expected tool argument delta before completion.
  Observed completed tool call without argument delta.
```

Also produce a machine-readable report.

For example:

```json
{
  "profile": "v1",
  "reference": "openai:2026-08-08",
  "target": {
    "model": "local-model"
  },
  "results": {
    "responses.core": {
      "passed": 18,
      "failed": 0
    },
    "responses.streaming": {
      "passed": 14,
      "failed": 1
    }
  }
}
```

Do not reduce the result to a single arbitrary percentage.

Per-capability results are more useful.

---

## 13. Reference vs Documented Behaviour

Where practical, distinguish between:

- documented OpenAI API expectations;
- official SDK expectations;
- observed OpenAI reference behaviour.

A candidate may occasionally satisfy the documented contract while differing from the live OpenAI implementation.

That difference should be visible rather than automatically treated as equivalent to protocol failure.

Tests may eventually carry lightweight provenance metadata such as:

```yaml
source:
  - documentation
  - sdk
  - reference_observation
```

Keep this simple in v1.

---

## 14. Repository Shape

Keep the initial codebase uncomplicated.

Possible layout:

```text
oai-conformance/
├── pyproject.toml
├── README.md
│
├── src/
│   └── oai_conformance/
│       ├── cli.py
│       ├── client.py
│       ├── capture.py
│       ├── normalize.py
│       ├── compare.py
│       └── report.py
│
├── tests/
│   ├── responses/
│   ├── tools/
│   ├── vision/
│   └── chat/
│
├── fixtures/
│   └── images/
│
└── references/
    └── openai/
        └── YYYY-MM-DD/
```

Pytest is a reasonable execution layer.

Avoid unnecessary abstraction before real tests require it.

---

## 15. CLI

A minimal initial interface might be:

```bash
# test candidate against active reference
oai-conformance test \
    --base-url http://localhost:8080/v1 \
    --model my-model

# selected suite
oai-conformance test \
    --base-url http://localhost:8080/v1 \
    --model my-model \
    --suite responses

# create a fresh OpenAI reference capture
oai-conformance capture \
    --model gpt-5-mini
```

Exact command names can evolve.

The default reference should simply be the current reference set shipped with the installed framework.

---

## 16. Cost and Token Discipline

The complete suite should be intentionally cheap to capture and cheap to run.

Minimize:

- input tokens;
- output tokens;
- number of live OpenAI requests;
- image size;
- execution time.

Prefer prompts such as:

```text
Reply exactly: OK
```

rather than conversational prompts.

Tool tests should use tiny schemas and tiny argument objects.

Vision fixtures should be minimal.

Where several assertions can safely be derived from one request, reuse that observation.

Do not combine unrelated behaviours merely to save requests if it makes failures difficult to diagnose.

---

## 17. Test Corpus Evolution

The test corpus is expected to grow as real compatibility problems are discovered.

Typical sources of new tests may include:

- bugs discovered in Cusco;
- incompatibilities reported in llama.cpp;
- Ollama issues;
- vLLM behaviour;
- gateway implementations;
- OpenAI API changes;
- failures encountered by real client applications.

When the corpus changes, capture a fresh OpenAI reference set.

Do not extend the old one.

This keeps each reference set internally coherent.

---

## 18. CI Use

Downstream projects should be able to consume the framework easily.

For example:

```bash
docker compose up -d server

oai-conformance test \
    --base-url http://localhost:8080/v1 \
    --model test-model \
    --profile responses-tools-vision
```

No OpenAI credentials should be required.

CI runs exclusively against the checked-in reference set.

Exit non-zero when any conformance probe fails.

Machine-readable output should make GitHub Actions summaries or badges possible later, but badge infrastructure is not required for v1.

---

## 19. Explicit Non-Goals for v1

Do not initially attempt comprehensive testing of:

- Realtime;
- audio;
- image generation;
- embeddings;
- fine-tuning;
- batches;
- administration APIs;
- every file API behaviour;
- every hosted OpenAI tool;
- performance;
- model quality;
- security auditing.

These may be added later if useful.

The project succeeds when it provides trustworthy compatibility testing for Responses, tools, vision and basic Chat Completions.

---

## 20. v1 Success Criteria

v1 is complete when:

1. A user can point the framework at an arbitrary OpenAI-compatible base URL and model.
2. Normal client-level tests use the official OpenAI Python SDK.
3. Responses core compatibility is covered.
4. Responses streaming compatibility is covered.
5. Function/tool calling is tested through a complete call/result/continuation lifecycle.
6. Vision input is tested with small deterministic fixtures.
7. Basic Chat Completions compatibility is covered.
8. The framework can capture a fresh reference set from the real OpenAI API.
9. OpenAI authentication is needed only during capture.
10. Capture credentials are not persisted in the reference output.
11. ChatGPT/Codex OAuth may be used for capture where available.
12. Captured observations are normalized and usable offline.
13. Reference sets are immutable once created.
14. A changed test corpus always requires a fresh reference capture.
15. Historical reference sets need not remain in the working tree.
16. Every run executes the complete corpus and reports unsupported behaviour as failure.
17. Results are available in concise human-readable and machine-readable forms.
18. No test depends on Cusco, llama.cpp, Ollama or another particular implementation.
19. Existing llama.cpp tests have been reviewed as prior art without becoming the framework specification.
20. The complete suite remains small enough to run frequently during API-server development.

---

## 21. Longer-Term Direction

If v1 proves useful, later versions can grow from actual ecosystem failures.

Possible additions include:

- Conversations;
- deeper Responses state semantics;
- `previous_response_id`;
- structured outputs;
- richer tool behaviour;
- hosted tools;
- file inputs;
- WebSocket Responses;
- Realtime;
- additional official SDKs;
- reusable compatibility profiles;
- implementation comparison matrices;
- CI badges;
- regression cases derived from real-world incompatibilities.

The guiding rule should remain:

> Add tests because they represent observable compatibility behaviour real clients depend upon, not merely because another API field exists.
