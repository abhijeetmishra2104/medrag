# syntax=docker/dockerfile:1
# Hugging Face Space (Docker SDK, free CPU): Qdrant and the MedRAG service in one container.
#
# Public models are baked into the image, so a cold start only reads them from disk. The index (a Qdrant
# snapshot and the BM25 files) is fetched at start-up from a private Hugging Face dataset, using the
# Space's HF_TOKEN secret. Build from the repository root: docker build -f deploy/space/Dockerfile .

FROM qdrant/qdrant:v1.20.3 AS qdrant

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
RUN pip install "uv==0.13.13"
WORKDIR /src
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra serve --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra serve --no-editable

FROM python:3.12-slim
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    TOKENIZERS_PARALLELISM=false \
    MEDRAG_LOG_JSON=true \
    MEDRAG_DATA=/data \
    MEDRAG_INDEX__QDRANT_URL=http://127.0.0.1:6333 \
    MEDRAG_RETRIEVAL__SPARSE__INDEX_DIR=/data/bm25 \
    MEDRAG_RAG__TRACE_PATH=/tmp/medrag/traces.jsonl \
    MEDRAG_SERVE__FEEDBACK_PATH=/tmp/medrag/feedback.jsonl \
    MEDRAG_SERVE__START_WAIT_S=900 \
    MEDRAG_SERVE__DAILY_ANSWER_CAP=300 \
    MEDRAG_RETRIEVAL__RERANK__DEPTH=20 \
    MEDRAG_RETRIEVAL__RERANK__QUANTIZE=true \
    MEDRAG_LLM__CACHE__PATH=/tmp/medrag/llm.sqlite \
    QDRANT__TELEMETRY_DISABLED=true \
    QDRANT__STORAGE__STORAGE_PATH=/tmp/qdrant/storage \
    QDRANT__STORAGE__SNAPSHOTS_PATH=/tmp/qdrant/snapshots
RUN apt-get update && apt-get install -y --no-install-recommends libunwind8 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user && mkdir -p /models /data /app \
    && chown -R user /models /data /app
COPY --from=qdrant /qdrant/qdrant /usr/local/bin/qdrant
# Fail the build, not the start-up, if Qdrant misses a system library.
RUN ! ldd /usr/local/bin/qdrant | grep "not found"
COPY --from=build /opt/venv /opt/venv
COPY --chown=user configs /app/configs
COPY --chown=user deploy/space/start.sh /app/start.sh
WORKDIR /app
USER user
# Download the configured embedder and cross-encoder now (public models).
RUN python -c "from medrag.config import load_settings; from medrag.index.embed import Embedder; \
from medrag.rerank.reranker import CrossEncoderReranker; s = load_settings(); \
Embedder(s.index.embed_model, 'cpu', s.index.query_prefix); r = s.retrieval.rerank; \
CrossEncoderReranker(r.model, 'cpu', r.batch_size, r.max_length)"
EXPOSE 7860
CMD ["sh", "/app/start.sh"]
