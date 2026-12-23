"""The demo as a Gradio app for a free Hugging Face ZeroGPU Space (``deploy/zerogpu/app.py``).

Free accounts can no longer create Docker Spaces; they can host Gradio Spaces on ZeroGPU, where a GPU is
lent to a function for the length of one call. So on that host:

- the index lives in memory (``index.qdrant_url: memory``, :mod:`medrag.index.memory`): chunk files, vectors
  and BM25 files are downloaded from a private dataset at start-up;
- the cross-encoder runs on the lent GPU (only its ``score`` call is wrapped, so the GPU is held for well
  under a second per question); everything else runs on the CPU;
- answers stream through the same :func:`medrag.serve.app.answer_events` as the HTTP service, with the same
  guardrails, caches, rate limit and daily cap.

Nothing here imports Gradio, so it is tested without it.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from medrag.serve.guard import NOTICE

MAX_QUESTION_CHARS = 1000
MIN_QUESTION_CHARS = 3


HOST_DEFAULTS = {
    # A public demo on free language-model quotas: at most this many new answers per UTC day; after
    # that, questions get the papers without a written answer (the same value as the Docker form).
    "MEDRAG_SERVE__DAILY_ANSWER_CAP": "300",
    "MEDRAG_LOG_JSON": "true",
    "MEDRAG_RAG__TRACE_PATH": "/tmp/medrag/traces.jsonl",
    "MEDRAG_SERVE__FEEDBACK_PATH": "/tmp/medrag/feedback.jsonl",
    "MEDRAG_LLM__CACHE__PATH": "/tmp/medrag/llm.sqlite",
    "TOKENIZERS_PARALLELISM": "false",
}


def configure(data_dir: Path) -> None:
    """Point the settings at the downloaded index and set the host defaults (Space variables win)."""
    defaults = {
        "MEDRAG_INDEX__QDRANT_URL": "memory",
        "MEDRAG_INDEX__CHUNKS_DIR": str(data_dir / "chunks"),
        "MEDRAG_INDEX__VECTORS_DIR": str(data_dir / "vectors"),
        "MEDRAG_RETRIEVAL__SPARSE__INDEX_DIR": str(data_dir / "bm25"),
        **HOST_DEFAULTS,
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def fetch_index(repo: str, data_dir: Path, token: str | None) -> float:
    """Download the private index dataset (chunks, vectors, BM25) unless it is already there."""
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    if not (data_dir / "manifest.json").exists():
        snapshot_download(repo, repo_type="dataset", local_dir=data_dir, token=token)
    return time.perf_counter() - t0


def on_gpu(score: Callable[..., Any], gpu: Callable[..., Any] | None) -> Callable[..., Any]:
    """``score`` wrapped by the ZeroGPU decorator when there is one (``spaces.GPU``), else unchanged."""
    return gpu(score) if gpu is not None else score


def find_reranker(retriever: Any, depth: int = 5) -> Any | None:
    """The cross-encoder inside a chain of wrapped retrievers (``reranker`` / ``base`` / ``inner``)."""
    seen = retriever
    for _ in range(depth):
        if seen is None:
            return None
        found = getattr(seen, "reranker", None)
        if found is not None and hasattr(found, "score"):
            return found
        seen = getattr(seen, "base", None) or getattr(seen, "inner", None)
    return None


def check_question(question: str) -> str | None:
    """A message for a question the service would reject, else None."""
    q = question.strip()
    if len(q) < MIN_QUESTION_CHARS:
        return "Please type a research question."
    if len(q) > MAX_QUESTION_CHARS:
        return f"Please keep the question under {MAX_QUESTION_CHARS} characters."
    return None


def sources_markdown(passages: list[dict[str, Any]], cited: set[int] | None = None) -> str:
    if not passages:
        return ""
    lines = ["**Papers given to the model**", ""]
    for p in passages:
        mark = " ✓ cited" if cited and p["number"] in cited else ""
        where = ", ".join(str(x) for x in (p.get("journal"), p.get("year")) if x)
        kinds = f" · {', '.join(p['study_types'])}" if p.get("study_types") else ""
        lines.append(
            f"{p['number']}. [{p['title']}]({p['url']}) — {where}{kinds} · PMID {p['pmid']}{mark}"
        )
    return "\n".join(lines)


def done_markdown(done: dict[str, Any]) -> str:
    parts = [done.get("answer") or ""]
    warnings = [w for w in done.get("warnings", []) if w]
    if done.get("status") == "answered" and done.get("citations"):
        n = len({c["pmid"] for c in done["citations"]})
        parts.append(f"*{n} cited paper{'s' if n != 1 else ''}, every citation checked.*")
    if warnings:
        parts.append(f"*{len(warnings)} sentence(s) only weakly supported by their citations.*")
    parts.append(f"> {done.get('notice') or NOTICE}")
    return "\n\n".join(p for p in parts if p)


async def render(
    events: AsyncIterator[tuple[str, dict[str, Any]]],
) -> AsyncIterator[tuple[str, str]]:
    """(answer markdown, sources markdown) after each event of :func:`answer_events`."""
    answer, sources, passages = "", "", []
    async for event, data in events:
        if event == "sources":
            passages = data["passages"]
            sources = sources_markdown(passages)
            yield "*Reading the papers…*" if passages else "", sources
        elif event == "token":
            answer += data["text"]
            yield answer, sources
        elif event == "done":
            cited = {c["number"] for c in data.get("citations", [])}
            yield done_markdown(data), sources_markdown(passages, cited)


def footer(versions: dict[str, str], daily_left: int | None) -> str:
    keys = ("commit", "index", "embedder", "retrieval", "reranker", "prompt", "llm")
    bits = [f"{k} `{versions[k]}`" for k in keys if versions.get(k)]
    if daily_left is not None:
        bits.append(f"answers left today: {daily_left}")
    return " · ".join(bits)
