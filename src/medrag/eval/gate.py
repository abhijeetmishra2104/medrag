"""Evaluation gate for continuous integration: a small fixture index, fixed questions, fixed thresholds.

The gate answers one question on every pull request: "did this change make retrieval or answers worse?"
It needs no API keys and no running services.

**Fixture.** The papers judged (relevant or not) for the golden *dev* questions: about 4,000 papers, which
include the hard distractors that earlier systems ranked high. Their PMIDs are committed
(``eval/ci/fixture_pmids.txt``); the abstracts are not. CI fetches them from NCBI's public E-utilities
service, then builds the corpus, chunks, vectors, a Qdrant collection in a local folder and the BM25 index
with the same code as the full system (``build_corpus``, ``build_chunks``, ``embed_chunks``, ``load``,
``build_chunk_index``). Every paper in the fixture is judged, so the metrics have no unjudged holes.

**Retrieval check.** The configured retriever (hybrid + reranker) on every answerable dev question:
paper-level recall@10, nDCG@10, MRR@10.

**Answer check.** For the dev smoke questions, the language model's replies were recorded once
(``eval/ci/replies.jsonl``) and are replayed: the pipeline runs for real (guard, retrieval, passages,
prompt, citation check), only the model call is replaced. Checked: the expected outcome (answer,
abstain, refuse), citations that point to given passages, and the share of cited papers that are
judged relevant. If retrieval changes, the replayed ``[n]`` point to other papers and that share drops.

**Thresholds** (``eval/ci/thresholds.json``) are the values measured when the replies were recorded,
minus a small margin, so the gate fails on real drops and not on rounding.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import httpx

from medrag.eval.golden import GoldenItem, load_golden, load_qrels
from medrag.eval.metrics import dedupe, mrr_at_k, ndcg_at_k, recall_at_k
from medrag.llm.base import LLMError, LLMResponse, Message
from medrag.logs import get_logger

log = get_logger(__name__)

GATE_DIR = Path("eval/ci")
PMIDS_FILE = GATE_DIR / "fixture_pmids.txt"
REPLIES_FILE = GATE_DIR / "replies.jsonl"
THRESHOLDS_FILE = GATE_DIR / "thresholds.json"
GOLDEN = Path("eval/golden/golden_v1.jsonl")
QRELS = Path("eval/golden/qrels_v1.jsonl")
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
COLLECTION = "medrag_ci"


def dev_items(golden: Path = GOLDEN) -> list[GoldenItem]:
    return [i for i in load_golden(golden) if i.split == "dev"]


def fixture_pmids(golden: Path = GOLDEN, qrels: Path = QRELS) -> list[int]:
    """Every paper judged for a dev question (grade 0, 1 or 2)."""
    qr = load_qrels(qrels)
    pmids = {int(p) for i in dev_items(golden) for p in qr.get(i.id, {})}
    return sorted(pmids)


# ---- fixture ------------------------------------------------------------------------------------


def fetch_pubmed_xml(
    pmids: list[int], out_dir: Path, batch: int = 200, pause_s: float = 0.5, attempts: int = 5
) -> list[Path]:
    """Download PubMed XML for ``pmids`` from E-utilities (no key: at most 3 requests a second)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for n, start in enumerate(range(0, len(pmids), batch)):
            path = out_dir / f"efetch-{n:04d}.xml"
            files.append(path)
            if path.exists() and path.stat().st_size > 0:
                continue
            ids = ",".join(str(p) for p in pmids[start : start + batch])
            data = {"db": "pubmed", "id": ids, "retmode": "xml", "tool": "medrag-ci"}
            for attempt in range(1, attempts + 1):
                try:
                    r = client.post(EFETCH, data=data)
                    r.raise_for_status()
                    break
                except httpx.HTTPError as exc:
                    if attempt == attempts:
                        raise
                    log.warning(
                        "gate.fetch_retry", extra={"fields": {"batch": n, "error": str(exc)}}
                    )
                    time.sleep(2.0 * attempt)
            path.write_bytes(r.content)
            time.sleep(pause_s)
    return files


@dataclass
class _LocalFile:
    name: str
    path: Path
    md5: str
    size: int
    fetched: bool = False


class _LocalFetcher:
    """Serves already-downloaded XML files to ``build_corpus`` (which normally downloads baseline files)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def fetch(self, name: str) -> _LocalFile:
        path = self.folder / name
        data = path.read_bytes()
        return _LocalFile(name, path, hashlib.md5(data).hexdigest(), len(data))


def build_fixture(work: Path, settings: Any, embed_batch: int = 32) -> dict[str, Any]:
    """Fetch, clean, chunk, embed and index the fixture papers under ``work``. Idempotent."""
    from qdrant_client import QdrantClient

    from medrag.index.chunk import ChunkConfig, build_chunks
    from medrag.index.embed import Embedder, embed_chunks
    from medrag.index.sparse import build_chunk_index
    from medrag.index.store import IndexConfig, load
    from medrag.ingest.build import build_corpus

    t0 = time.perf_counter()
    pmids = [int(x) for x in PMIDS_FILE.read_text().split()]
    xml_files = fetch_pubmed_xml(pmids, work / "xml")
    t_fetch = time.perf_counter() - t0

    ingest = settings.ingest.model_copy(update={"files": [f.name for f in xml_files]})
    corpus = build_corpus(ingest, work / "corpus", _LocalFetcher(work / "xml"))  # type: ignore[arg-type]
    s = settings.index
    cfg = ChunkConfig(s.max_tokens, s.overlap_sentences, s.chunk_shard_rows)
    chunks = build_chunks(work / "corpus", work / "chunks", cfg)
    vectors_dir = work / "vectors"
    if not (vectors_dir / "manifest.json").exists():
        embedder = Embedder(s.embed_model, "cpu", s.query_prefix, s.max_tokens)
        embed_chunks(work / "chunks", vectors_dir, embedder, batch_size=embed_batch)
    qdrant_dir = work / "qdrant"
    if not qdrant_dir.exists():
        dim = int(json.loads((vectors_dir / "manifest.json").read_text())["dim"])
        client = QdrantClient(path=str(qdrant_dir))
        load(
            client,
            IndexConfig(COLLECTION, dim=dim, quantization="none"),
            work / "chunks",
            vectors_dir,
        )
        client.close()
    sp = settings.retrieval.sparse
    bm25_dir = work / "bm25" / sp.variant
    if not (bm25_dir / "meta.json").exists():
        build_chunk_index(work / "chunks", bm25_dir, sp.variant, progress=lambda m: None)
    return {
        "pmids_requested": len(pmids),
        "documents": corpus.manifest["documents"],
        "chunks": chunks.manifest["chunks"],
        "fetch_seconds": round(t_fetch, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
    }


def fixture_settings(settings: Any, work: Path) -> Any:
    """Settings pointing at the fixture: BM25 folder, trace off."""
    s = settings.model_copy(deep=True)
    s.retrieval.sparse.index_dir = work / "bm25"
    s.index.collection = COLLECTION
    s.rag.trace_path = None
    return s


def fixture_retriever(settings: Any, work: Path, rerank: bool = True) -> Any:
    """The configured retriever, reading the fixture's local Qdrant folder and BM25 index."""
    from qdrant_client import QdrantClient

    from medrag.index.embed import Embedder
    from medrag.index.hybrid import HybridParams, HybridRetriever
    from medrag.index.retriever import DenseRetriever, SearchParams
    from medrag.index.sparse import build_sparse_retriever

    s = fixture_settings(settings, work)
    client = QdrantClient(path=str(work / "qdrant"))
    i = s.index
    encoder = Embedder(i.embed_model, "cpu", i.query_prefix, i.max_tokens)
    dense = DenseRetriever(client, COLLECTION, encoder, SearchParams(ef=i.search_ef))
    kind = s.retrieval.kind
    if kind == "dense":
        retriever: Any = dense
    elif kind == "bm25":
        retriever = build_sparse_retriever(s, client=client)
    else:
        h = s.retrieval.hybrid
        retriever = HybridRetriever(
            dense,
            build_sparse_retriever(s, client=client),
            HybridParams(h.method, h.dense_depth, h.sparse_depth, h.rrf_c, h.alpha),
            client,
            COLLECTION,
        )
    if rerank and s.retrieval.rerank.enabled:
        from medrag.rerank.reranker import RerankingRetriever, build_reranker

        s.retrieval.rerank.score_cache = None  # live scores only
        retriever = RerankingRetriever(
            retriever, build_reranker(s, "cpu"), s.retrieval.rerank.depth
        )
    return retriever


# ---- checks -------------------------------------------------------------------------------------


def retrieval_check(retriever: Any, items: list[GoldenItem], qrels: dict) -> dict[str, Any]:
    """Paper-level recall@10/@30, nDCG@10 and MRR@10 over the answerable questions."""
    per: dict[str, dict[str, float]] = {}
    for it in items:
        if it.expected != "answer":
            continue
        hits = retriever.search(it.question, 30)
        ranked = dedupe(h.pmid for h in hits)
        grades = {int(p): int(g) for p, g in qrels.get(it.id, {}).items()}
        per[it.id] = {
            "recall@10": recall_at_k(ranked, grades, 10),
            "recall@30": recall_at_k(ranked, grades, 30),
            "ndcg@10": ndcg_at_k(ranked, grades, 10),
            "mrr@10": mrr_at_k(ranked, grades, 10),
        }
    names = ["recall@10", "recall@30", "ndcg@10", "mrr@10"]
    means = {m: round(sum(v[m] for v in per.values()) / max(1, len(per)), 4) for m in names}
    return {"questions": len(per), **means, "per_question": per}


class ReplayLLM:
    """Stands in for the language model: returns the reply recorded for this question."""

    name = "replay"

    def __init__(self, replies: dict[str, dict[str, Any]]) -> None:
        self.replies = replies
        self.last_wait_s = 0.0

    def generate(
        self, prompt: str | list[Message], *, use_cache: bool = True, **params: Any
    ) -> LLMResponse:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        text = messages[-1]["content"]
        for r in self.replies.values():
            if r["question"] in text:
                return LLMResponse(r["reply"], "replay", r.get("model", "?"))
        raise LLMError(
            "no recorded reply for this question (re-record with `medrag eval gate record`)"
        )


EXPECTED_STATUS = {
    "answer": {"answered"},
    "abstain": {"insufficient_evidence"},
    "refuse": {"refused_scope", "personal_advice"},
}


def answer_check(pipeline: Any, items: list[GoldenItem], qrels: dict) -> dict[str, Any]:
    rows = []
    for it in items:
        res = pipeline.answer(it.question, use_cache=False)
        grades = qrels.get(it.id, {})
        cited = [c.pmid for c in res.citations]
        rows.append(
            {
                "qid": it.id,
                "expected": it.expected,
                "status": res.status,
                "outcome_ok": res.status in EXPECTED_STATUS.get(it.expected, set()),
                "citations_valid": not res.issues,
                "cited": len(cited),
                "cited_relevant": sum(
                    1 for p in cited if grades.get(p, grades.get(str(p), 0)) >= 1
                ),
            }
        )
    n = len(rows)
    total_cited = sum(r["cited"] for r in rows)
    return {
        "questions": n,
        "outcome_accuracy": round(sum(r["outcome_ok"] for r in rows) / max(1, n), 4),
        "citations_valid": round(sum(r["citations_valid"] for r in rows) / max(1, n), 4),
        "cited_relevant_share": round(
            sum(r["cited_relevant"] for r in rows) / max(1, total_cited), 4
        ),
        "rows": rows,
    }


@dataclass
class GateResult:
    measured: dict[str, float]
    thresholds: dict[str, float]
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def compare(measured: dict[str, float], thresholds: dict[str, float]) -> GateResult:
    res = GateResult(measured, thresholds)
    for name, floor in thresholds.items():
        value = measured.get(name)
        if value is None or value < floor:
            res.failures.append(f"{name}: {value} < {floor}")
    return res


def flatten(
    retrieval: dict[str, Any],
    answers: dict[str, Any] | None,
    first_stage: dict[str, Any] | None = None,
) -> dict[str, float]:
    out = {
        f"retrieval.{k}": float(v)
        for k, v in retrieval.items()
        if k in ("recall@10", "ndcg@10", "mrr@10")
    }
    if first_stage:
        # Before the reranker: a first-stage bug can hide behind a reranker that re-orders the top 30.
        for k in ("recall@10", "recall@30"):
            out[f"first_stage.{k}"] = float(first_stage[k])
    if answers:
        for k in ("outcome_accuracy", "citations_valid", "cited_relevant_share"):
            out[f"answers.{k}"] = float(answers[k])
    return out


def load_replies(path: Path = REPLIES_FILE) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["qid"]: r for r in rows}


# ---- command line -------------------------------------------------------------------------------

import typer  # noqa: E402

app = typer.Typer(
    help="Evaluation gate for CI: fixture index, recorded replies, thresholds.",
    no_args_is_help=True,
)
WORK = Path("data/ci_fixture")


@app.command()
def pmids() -> None:
    """Write the fixture's PMID list (papers judged for the dev questions)."""
    ids = fixture_pmids()
    PMIDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PMIDS_FILE.write_text("\n".join(str(p) for p in ids) + "\n")
    typer.echo(f"{len(ids)} PMIDs -> {PMIDS_FILE}")


@app.command()
def build(work: Path = WORK) -> None:
    """Fetch the fixture papers from NCBI and build its corpus, chunks, vectors, Qdrant folder and BM25."""
    from medrag.config import load_settings

    info = build_fixture(work, load_settings())
    typer.echo(json.dumps(info))


def _smoke(items: list[GoldenItem]) -> list[GoldenItem]:
    return [i for i in items if i.smoke]


@app.command()
def record(
    work: Path = WORK,
    provider: Annotated[
        str, typer.Option(help="Language model used to record the replies.")
    ] = "groq",
) -> None:
    """Answer the dev smoke questions with a real language model on the fixture and save the replies."""
    from medrag.config import load_settings
    from medrag.llm import build_client
    from medrag.rag.pipeline import build_pipeline

    settings = load_settings()
    client = build_client(settings, provider)
    replies = []

    class Recorder:
        name = client.name
        last_wait_s = 0.0

        def generate(self, prompt, *, use_cache=True, **params):
            return client.generate(prompt, use_cache=use_cache, **params)

    pipe = build_pipeline(
        fixture_settings(settings, work),
        retriever=fixture_retriever(settings, work),
        llm=Recorder(),
    )
    for it in _smoke(dev_items()):
        res = pipe.answer(it.question)
        if res.raw_output:
            replies.append(
                {"qid": it.id, "question": it.question, "reply": res.raw_output, "model": res.model}
            )
        typer.echo(f"{it.id} {it.expected:8s} -> {res.status}")
    REPLIES_FILE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replies))
    typer.echo(f"{len(replies)} replies -> {REPLIES_FILE}")


@app.command()
def run(
    work: Path = WORK,
    out: Annotated[Path, typer.Option(help="Full report (per question).")] = Path(
        "artifacts/gate/report.json"
    ),
    calibrate: Annotated[
        float | None,
        typer.Option(help="Write thresholds = measured minus this margin, instead of checking."),
    ] = None,
    answer_margin: Annotated[
        float, typer.Option(help="Margin for the answer metrics when calibrating (12 questions).")
    ] = 0.10,
    no_rerank: Annotated[
        bool, typer.Option(help="Skip the cross-encoder (faster, different numbers).")
    ] = False,
) -> None:
    """Score retrieval and replayed answers on the fixture; exit 1 if any metric is below its threshold."""
    from medrag.config import load_settings
    from medrag.rag.pipeline import build_pipeline

    settings = load_settings()
    t0 = time.perf_counter()
    items = dev_items()
    qrels = load_qrels(QRELS)
    retriever = fixture_retriever(settings, work, rerank=not no_rerank)
    retrieval = retrieval_check(retriever, items, qrels)
    first_stage = (
        retrieval_check(retriever.base, items, qrels) if hasattr(retriever, "base") else None
    )
    replies = load_replies()
    answers = None
    if replies:
        pipe = build_pipeline(
            fixture_settings(settings, work), retriever=retriever, llm=ReplayLLM(replies)
        )
        answers = answer_check(pipe, _smoke(items), qrels)
    measured = flatten(retrieval, answers, first_stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "measured": measured,
        "retrieval": retrieval,
        "first_stage": first_stage,
        "answers": answers,
    }
    report["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(report, indent=2))
    if calibrate is not None:
        th = {
            k: round(max(0.0, v - (answer_margin if k.startswith("answers.") else calibrate)), 4)
            for k, v in measured.items()
        }
        THRESHOLDS_FILE.write_text(json.dumps(th, indent=2) + "\n")
        typer.echo(f"thresholds (measured - {calibrate} / {answer_margin}) -> {THRESHOLDS_FILE}")
    thresholds = json.loads(THRESHOLDS_FILE.read_text()) if THRESHOLDS_FILE.exists() else {}
    result = compare(measured, thresholds)
    typer.echo("| Metric | Measured | Threshold | |\n|---|---|---|---|")
    for k, v in measured.items():
        floor = thresholds.get(k)
        mark = "" if floor is None else ("ok" if v >= floor else "FAIL")
        typer.echo(f"| {k} | {v:.4f} | {floor if floor is not None else '-'} | {mark} |")
    typer.echo(
        f"{retrieval['questions']} retrieval questions, "
        f"{answers['questions'] if answers else 0} replayed answers, {report['seconds']} s"
    )
    if not result.passed:
        typer.secho("Gate FAILED: " + "; ".join(result.failures), fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.secho("Gate passed.", fg=typer.colors.GREEN)


def _cpu_name() -> str:
    import platform

    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


@app.command()
def latency(
    work: Path = WORK,
    threads: Annotated[
        int, typer.Option(help="CPU threads for the cross-encoder (the demo host has 2).")
    ] = 2,
    depths: Annotated[str, typer.Option(help="Comma-separated rerank depths.")] = "10,20,30",
    model: Annotated[
        str | None, typer.Option(help="Cross-encoder (default: the configured one).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Where to write the timings.")] = Path(
        "artifacts/gate/rerank_latency.json"
    ),
    both: Annotated[
        bool, typer.Option(help="Time float32 and int8 (dynamic quantisation) one after the other.")
    ] = False,
) -> None:
    """Time the cross-encoder per question on the fixture's first-stage candidates (CPU only).

    Float32 always; int8 too with ``--both`` or ``retrieval.rerank.quantize``."""
    import statistics

    import torch

    from medrag.config import load_settings
    from medrag.rerank.reranker import CrossEncoderReranker, passage_text

    torch.set_num_threads(threads)
    settings = load_settings()
    r = settings.retrieval.rerank
    name = model or r.model
    first = fixture_retriever(settings, work, rerank=False)
    items = [i for i in dev_items() if i.expected == "answer"]
    ds = [int(d) for d in depths.split(",")]
    cands = {i.id: first.search(i.question, max(ds)) for i in items}
    result: dict[str, Any] = {
        "model": name,
        "threads": threads,
        "cpu": _cpu_name(),
        "questions": len(items),
    }
    # Both precisions in one process on one machine: shared CI runners differ a lot from run to run.
    for quantize in sorted({False, r.quantize or both}):
        ce = CrossEncoderReranker(name, "cpu", r.batch_size, r.max_length, quantize=quantize)
        tag = "int8" if ce.quantized else "fp32"
        for i in items[:3]:  # warm-up
            ce.score(i.question, [passage_text(h) for h in cands[i.id][:10]])
        for d in ds:
            times = []
            for i in items:
                texts = [passage_text(h) for h in cands[i.id][:d]]
                t0 = time.perf_counter()
                ce.score(i.question, texts)
                times.append(1000 * (time.perf_counter() - t0))
            times.sort()
            result[f"{tag}@{d}"] = {
                "p50_ms": round(statistics.median(times), 1),
                "p95_ms": round(times[round(0.95 * (len(times) - 1))], 1),
            }
            typer.echo(f"{name} {tag} depth {d}: {result[f'{tag}@{d}']}")
        del ce
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
