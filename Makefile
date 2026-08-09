SHELL := /bin/sh

CONFIG ?= config.yaml
CAPTURE_DATE ?= $(shell date -u +%Y-%m-%d)
CAPTURE_OUTPUT ?= references/openai/$(CAPTURE_DATE).json

.PHONY: help target capture

help:
	@printf '%s\n' \
	  'make target                         Test every probe against config.yaml via Docker' \
	  'make capture                        Capture using config.yaml settings' \
	  'Variables: CONFIG, CAPTURE_DATE, CAPTURE_OUTPUT'

target:
	@test -f "$(CONFIG)" || { echo "Missing $(CONFIG); copy config.example.yaml first" >&2; exit 2; }
	@mkdir -p reports
	@test -w reports || { echo "reports is not writable by the current user" >&2; exit 2; }
	docker compose run --rm --build --user "$$(id -u):$$(id -g)" -v "$(abspath $(CONFIG)):/config/config.yaml:ro" oai-lens test

capture:
	@test -f "$(CONFIG)" || { echo "Missing $(CONFIG); copy config.example.yaml first" >&2; exit 2; }
	uv run oai-lens --config "$(CONFIG)" capture --output "$(CAPTURE_OUTPUT)"
