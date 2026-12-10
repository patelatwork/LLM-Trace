# agenteval: CLI + web UI, with the Postgres driver and the Claude judge backend.
#   docker build -t agenteval .
#   docker run --rm -p 127.0.0.1:8765:8765 -v agenteval-data:/data agenteval
# The UI's built assets are committed under src/agenteval/web/static, so no Node stage.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/agenteval

WORKDIR /src
# Dependencies first, in their own layer, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --extra ui --extra postgres --extra anthropic
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --extra ui --extra postgres --extra anthropic \
    && rm -rf /src

ENV PATH=/opt/agenteval/bin:$PATH \
    AGENTEVAL_DB_URL=sqlite:////data/agenteval.db \
    AGENTEVAL_BLOB_DIR=/data/blobs
RUN useradd --create-home --uid 10001 agenteval && mkdir -p /data /work \
    && chown agenteval:agenteval /data /work
USER agenteval
WORKDIR /work
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=2)"]
ENTRYPOINT ["agenteval"]
CMD ["ui", "--host", "0.0.0.0", "--no-open"]
