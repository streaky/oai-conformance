SHELL := /bin/sh

CONFIG ?= config.yaml
CAPTURE_DATE ?= $(shell date -u +%Y-%m-%d)
CAPTURE_OUTPUT ?= references/openai/$(CAPTURE_DATE).json
RUN = docker compose run --rm --build --user "$$(id -u):$$(id -g)" -v "$(abspath $(CONFIG)):/config/config.yaml:ro"

.PHONY: help target capture

help:
	@printf '%s\n' \
	  'make target                         Test every probe against config.yaml via Docker' \
	  'make capture                        Capture OpenAI via Docker (requires OPENAI_API_KEY)' \
	  'Variables: CONFIG, CAPTURE_DATE, CAPTURE_OUTPUT'

target:
	@test -f "$(CONFIG)" || { echo "Missing $(CONFIG); copy config.example.yaml first" >&2; exit 2; }
	@mkdir -p reports
	@test -w reports || { echo "reports is not writable by the current user" >&2; exit 2; }
	$(RUN) oai-lens test

capture:
	@test -f "$(CONFIG)" || { echo "Missing $(CONFIG); copy config.example.yaml first" >&2; exit 2; }
	@output="$(CAPTURE_OUTPUT)"; dir=$$(dirname -- "$$output"); mkdir -p -- "$$dir" && \
	  $(RUN) -e OPENAI_API_KEY -v "$$(cd -- "$$dir" && pwd):/output" \
	    oai-lens capture --output "/output/$$(basename -- "$$output")"
