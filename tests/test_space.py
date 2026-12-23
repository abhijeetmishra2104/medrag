"""The Gradio demo's helpers (no Gradio needed)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from medrag.serve import space

PASSAGES = [
    {
        "number": 1,
        "pmid": 40000001,
        "title": "Vitamin D and fractures: a trial",
        "journal": "BMJ",
        "year": 2025,
        "study_types": ["Randomized Controlled Trial"],
        "url": "https://pubmed.ncbi.nlm.nih.gov/40000001/",
        "score": 9.1,
        "text": "...",
    },
    {
        "number": 2,
        "pmid": 40000002,
        "title": "Other",
        "journal": None,
        "year": 2025,
        "study_types": [],
        "url": "https://pubmed.ncbi.nlm.nih.gov/40000002/",
        "score": 1.0,
        "text": "...",
    },
]


def test_check_question() -> None:
    assert space.check_question("  ") is not None
    assert space.check_question("x" * (space.MAX_QUESTION_CHARS + 1)) is not None
    assert space.check_question("Does vitamin D prevent fractures?") is None


def test_render_streams_tokens_then_the_checked_answer() -> None:
    async def events():
        yield "meta", {"run_id": "r", "cache": "miss"}
        yield "sources", {"passages": PASSAGES}
        yield "token", {"text": "Trials show "}
        yield "token", {"text": "no effect [1]."}
        yield (
            "done",
            {
                "status": "answered",
                "answer": "Trials show no effect [1].",
                "citations": [{"number": 1, "pmid": 40000001}],
                "warnings": [],
                "notice": "Not medical advice.",
            },
        )

    async def collect():
        return [x async for x in space.render(events())]

    out = asyncio.run(collect())
    assert out[0][0] == "*Reading the papers…*" and "PMID 40000001" in out[0][1]
    assert out[1][0] == "Trials show " and out[2][0] == "Trials show no effect [1]."
    final, sources = out[-1]
    assert "1 cited paper, every citation checked" in final and "> Not medical advice." in final
    assert "PMID 40000001 ✓ cited" in sources and "PMID 40000002 ✓" not in sources
    assert "BMJ, 2025 · Randomized Controlled Trial" in sources


def test_find_reranker_and_on_gpu() -> None:
    class CE:
        def score(self, q, ps):
            return [0.0] * len(ps)

    class Rerank:
        def __init__(self):
            self.base, self.reranker = object(), CE()

    class Outer:
        def __init__(self):
            self.inner = Rerank()

    ce = space.find_reranker(Outer())
    assert isinstance(ce, CE)
    assert space.find_reranker(object()) is None
    calls = []

    def gpu(fn):
        def wrapped(*a):
            calls.append(a)
            return fn(*a)

        return wrapped

    assert space.on_gpu(ce.score, None) == ce.score
    assert space.on_gpu(ce.score, gpu)("q", ["a", "b"]) == [0.0, 0.0] and calls


def test_configure_keeps_values_already_set(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEDRAG_INDEX__QDRANT_URL", raising=False)
    monkeypatch.setenv("MEDRAG_INDEX__CHUNKS_DIR", "/custom")
    monkeypatch.delenv("MEDRAG_INDEX__VECTORS_DIR", raising=False)
    monkeypatch.delenv("MEDRAG_RETRIEVAL__SPARSE__INDEX_DIR", raising=False)
    for key in space.HOST_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    space.configure(tmp_path)
    import os

    assert os.environ["MEDRAG_INDEX__QDRANT_URL"] == "memory"
    assert os.environ["MEDRAG_INDEX__CHUNKS_DIR"] == "/custom"
    assert os.environ["MEDRAG_INDEX__VECTORS_DIR"] == str(tmp_path / "vectors")
    assert os.environ["MEDRAG_SERVE__DAILY_ANSWER_CAP"] == "300"


def test_footer() -> None:
    f = space.footer({"commit": "abc", "reranker": "m@30", "x": "y"}, 7)
    assert f == "commit `abc` · reranker `m@30` · answers left today: 7"
