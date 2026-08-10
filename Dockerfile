FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY oai_lens ./oai_lens
COPY fixtures ./fixtures
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim-bookworm

RUN useradd --create-home --uid 10001 lens
WORKDIR /app
COPY --from=build --chown=lens:lens /app/.venv /app/.venv
COPY --chown=lens:lens config.example.yaml /app/config.yaml
USER lens
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
VOLUME ["/output", "/references"]
ENTRYPOINT ["oai-lens", "--config", "/config/config.yaml"]
CMD ["test"]
