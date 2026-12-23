# syntax=docker/dockerfile:1
# CPU-only image for the MedRAG HTTP service. Two stages: install the locked dependencies (uv.lock, which
# pins CPU-only PyTorch on Linux) into a virtual environment, then copy only that environment into a slim
# runtime image without build tools or caches.

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
RUN pip install "uv==0.13.13"
WORKDIR /src
# Dependencies first (cached unless the lock changes), then the package itself.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra serve --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra serve --no-editable

FROM python:3.12-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    MEDRAG_LOG_JSON=true
RUN useradd --create-home --uid 1000 app && mkdir -p /models /app/data /app/artifacts \
    && chown -R app /models /app
COPY --from=build /opt/venv /opt/venv
COPY --chown=app configs /app/configs
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"
CMD ["medrag", "serve", "--host", "0.0.0.0", "--port", "8000"]
