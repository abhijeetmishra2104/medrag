"""``medrag trainset``: build the fine-tuning data step by step. Each step reads the previous step's file."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer

from medrag.config import load_settings

app = typer.Typer(
    help="Build training data: held-out set, passage sample, filters, negatives, splits."
)

OUT = Path("data/trainset")
EVAL = Path("eval")


def _held_out_path() -> Path:
    return OUT / "held_out.json"


@app.command("held-out")
def held_out(
    near_dup: Annotated[float, typer.Option(help="MinHash Jaccard for near-duplicates.")] = 0.5,
) -> None:
    """Every evaluation paper and question that must stay out of training data."""
    from medrag.trainset.leakage import build_held_out

    s = load_settings()
    t0 = time.time()
    held = build_held_out(
        s.data_dir / "corpus",
        EVAL / "golden" / "golden_v1.jsonl",
        [EVAL / "golden" / "qrels_v1.jsonl", EVAL / "filters" / "qrels_filters_v1.jsonl"],
        EVAL / "filters" / "filter_questions_v1.jsonl",
        s.data_dir / "beir",
        s.data_dir / "pubmedqa",
        near_dup,
    )
    held.save(_held_out_path())
    typer.echo(json.dumps(held.counts, indent=1))
    typer.echo(
        f"{len(held.pmids):,} held-out PMIDs -> {_held_out_path()} ({time.time() - t0:.0f} s)"
    )


@app.command()
def sample(
    n: Annotated[int, typer.Option(help="Passages to sample (one per paper).")] = 24_000,
    topics: Annotated[int, typer.Option(help="k-means topics.")] = 24,
    floor: Annotated[int, typer.Option(help="Minimum passages per stratum.")] = 2,
    seed: int = 0,
) -> None:
    """Stratified passage sample -> data/trainset/passages.parquet (+ sample_report.json)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.trainset.generate import EXAMPLE_PMIDS
    from medrag.trainset.leakage import HeldOut
    from medrag.trainset.sample import sample_passages

    s = load_settings()
    held = HeldOut.load(_held_out_path())
    t0 = time.time()
    res = sample_passages(
        s.data_dir / "chunks",
        s.data_dir / "vectors" / "bge-base-en-v1.5",
        set(held.pmids),
        n,
        k_topics=topics,
        floor=floor,
        seed=seed,
        exclude=EXAMPLE_PMIDS,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(res.rows), OUT / "passages.parquet", compression="zstd")
    res.report["seconds"] = round(time.time() - t0, 1)
    (OUT / "sample_report.json").write_text(json.dumps(res.report, indent=1))
    typer.echo(json.dumps({k: v for k, v in res.report.items() if "share" not in k}, indent=1))


def _passages() -> dict[str, dict]:
    import pyarrow.parquet as pq

    return {r["chunk_id"]: r for r in pq.read_table(OUT / "passages.parquet").to_pylist()}


@app.command("filter")
def filter_queries(
    job: Annotated[str, typer.Option(help="Folder in data/trainset/generated/.")] = "full",
    max_copy_run: Annotated[int, typer.Option(help="Reject at this many copied words.")] = 6,
) -> None:
    """Rule checks on generated queries -> data/trainset/<job>/queries.parquet (one row per query)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.trainset.generate import STYLES
    from medrag.trainset.leakage import HeldOut
    from medrag.trainset.quality import RuleChecker

    held = HeldOut.load(_held_out_path())
    checker = RuleChecker(held.query_index(), max_copy_run)
    passages = _passages()
    rows = []
    for f in sorted((OUT / "generated" / job).glob("queries-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            p = passages[rec["chunk_id"]]
            text = f"{p['title']}\n{p['text']}"
            for style in STYLES:
                q = (rec["queries"] or {}).get(style)
                reason = "unparsed" if q is None else checker.check(style, q, text)
                rows.append(
                    {
                        "qid": f"{rec['chunk_id']}:{style}",
                        "chunk_id": rec["chunk_id"],
                        "pmid": rec["pmid"],
                        "style": style,
                        "query": q or "",
                        "reason": reason,
                        "model": rec["model"],
                    }
                )
    out = OUT / job
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out / "queries.parquet", compression="zstd")
    from collections import Counter

    c = Counter(r["reason"] or "kept" for r in rows)
    typer.echo(f"{len(rows):,} queries from {len(rows) // 3:,} passages: {dict(c.most_common())}")
    by_style = Counter((r["style"], r["reason"] or "kept") for r in rows)
    for style in STYLES:
        typer.echo(
            f"  {style}: " + ", ".join(f"{k[1]} {v}" for k, v in by_style.items() if k[0] == style)
        )


@app.command("search")
def search_candidates(
    job: str = "full",
    depth: Annotated[int, typer.Option(help="Dense and BM25 list length.")] = 100,
    shard_size: int = 2000,
) -> None:
    """Dense + BM25 top lists for every query that passed the rules (resumable)."""
    import pyarrow.parquet as pq

    from medrag.trainset import candidates

    rows = [
        r for r in pq.read_table(OUT / job / "queries.parquet").to_pylist() if r["reason"] is None
    ]
    typer.echo(f"{len(rows):,} queries")
    candidates.run(rows, OUT / job / "candidates", load_settings(), depth, shard_size, typer.echo)


@app.command("roundtrip")
def roundtrip(job: str = "full") -> None:
    """Where each query's own passage and paper land in the dense and hybrid lists -> roundtrip.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.trainset import candidates
    from medrag.trainset.negatives import fused
    from medrag.trainset.quality import paper_rank, rank_of

    s = load_settings()
    alpha = s.retrieval.hybrid.alpha
    rows = [
        r for r in pq.read_table(OUT / job / "queries.parquet").to_pylist() if r["reason"] is None
    ]
    cands = candidates.load(OUT / job / "candidates")
    out = []
    for r in rows:
        c = cands.get(r["qid"])
        if c is None:
            continue
        pid = int(r["chunk_id"].split("-")[0]) * 1000 + int(r["chunk_id"].split("-")[1])
        hy = fused(c["dense_ids"], c["dense_scores"], c["bm25_ids"], c["bm25_scores"], alpha)
        out.append(
            {
                "qid": r["qid"],
                "style": r["style"],
                "dense_rank": rank_of(c["dense_ids"], pid),
                "dense_paper_rank": paper_rank(c["dense_ids"], r["pmid"]),
                "bm25_rank": rank_of(c["bm25_ids"], pid),
                "hybrid_rank": rank_of(hy, pid),
                "hybrid_paper_rank": paper_rank(hy, r["pmid"]),
            }
        )
    pq.write_table(pa.Table.from_pylist(out), OUT / job / "roundtrip.parquet")
    typer.echo(f"{len(out):,} queries with ranks")
    for col in ("dense_paper_rank", "hybrid_paper_rank", "bm25_rank"):
        line = []
        for k in (1, 5, 10, 20, 50, 100):
            share = sum(1 for o in out if o[col] is not None and o[col] <= k) / max(len(out), 1)
            line.append(f"@{k} {share:.3f}")
        typer.echo(f"  {col}: " + "  ".join(line))


def _kept_after_roundtrip(job: str, col: str, k: int) -> list[dict]:
    import pyarrow.parquet as pq

    rt = {r["qid"]: r for r in pq.read_table(OUT / job / "roundtrip.parquet").to_pylist()}
    rows = [r for r in pq.read_table(OUT / job / "queries.parquet").to_pylist() if r["qid"] in rt]
    return [r for r in rows if rt[r["qid"]][col] is not None and rt[r["qid"]][col] <= k]


def _chunk_texts(point_ids: set[int]) -> dict[int, str]:
    import pyarrow.parquet as pq

    s = load_settings()
    chunks = s.data_dir / "chunks"
    manifest = json.loads((chunks / "manifest.json").read_text())
    out: dict[int, str] = {}
    for o in manifest["outputs"]:
        for b in pq.ParquetFile(chunks / o["path"]).iter_batches(
            10_000, columns=["point_id", "title", "text"]
        ):
            for pid, title, text in zip(
                *(b.column(c).to_pylist() for c in b.schema.names), strict=True
            ):
                if pid in point_ids:
                    out[pid] = f"{title} {text}".strip()
    return out


@app.command("ce-input")
def ce_input(
    job: str = "full",
    roundtrip_col: Annotated[str, typer.Option(help="Rank column that must be <= k.")] = (
        "hybrid_paper_rank"
    ),
    roundtrip_k: int = 20,
    pool: Annotated[int, typer.Option(help="Candidates per query to score.")] = 30,
) -> None:
    """Pairs for cross-encoder scoring: each kept query's own passage first, then its candidates."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.trainset import candidates
    from medrag.trainset.leakage import HeldOut
    from medrag.trainset.negatives import candidate_pool, fused

    s = load_settings()
    held = set(HeldOut.load(_held_out_path()).pmids)
    rows = _kept_after_roundtrip(job, roundtrip_col, roundtrip_k)
    cands = candidates.load(OUT / job / "candidates")
    pairs, need = [], set()
    for r in rows:
        c = cands[r["qid"]]
        a, b = r["chunk_id"].split("-")
        pos = int(a) * 1000 + int(b)
        hy = fused(
            c["dense_ids"],
            c["dense_scores"],
            c["bm25_ids"],
            c["bm25_scores"],
            s.retrieval.hybrid.alpha,
        )
        cp = candidate_pool(hy, r["pmid"], held, pool)
        ids = [pos] + [pid for _, pid in cp]
        pairs.append(
            {
                "qid": r["qid"],
                "query": r["query"],
                "point_ids": ids,
                "ranks": [0] + [k for k, _ in cp],
            }
        )
        need.update(ids)
    texts = _chunk_texts(need)
    out = OUT / job / "ce_input"
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(pairs), out / "pairs.parquet", compression="zstd")
    pq.write_table(
        pa.table({"point_id": list(texts), "text": list(texts.values())}),
        out / "texts.parquet",
        compression="zstd",
    )
    n = sum(len(p["point_ids"]) for p in pairs)
    typer.echo(f"{len(pairs):,} queries, {n:,} pairs, {len(texts):,} distinct passages -> {out}")
