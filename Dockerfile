ARG PYTHON_IMAGE=python:3.15-slim-bookworm
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY oai_lens ./oai_lens
RUN uv sync --locked --no-dev --no-editable

FROM ${PYTHON_IMAGE}

RUN useradd --create-home --uid 10001 lens
WORKDIR /app
COPY --from=build --chown=lens:lens /app/.venv /app/.venv
COPY --chown=lens:lens config.example.yaml /app/config.yaml
USER lens
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
VOLUME ["/output", "/references"]
ENTRYPOINT ["oai-lens", "--config", "/config/config.yaml"]
CMD ["test"]
