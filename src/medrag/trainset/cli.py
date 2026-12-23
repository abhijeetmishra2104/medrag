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


@app.command()
def export(
    job: str = "full",
    roundtrip_col: str = "hybrid_paper_rank",
    roundtrip_k: int = 20,
    skip_top: Annotated[int, typer.Option(help="Drop candidates at fused rank <= this.")] = 0,
    abs_threshold: Annotated[
        float | None, typer.Option(help="Drop candidates with CE >= this.")
    ] = None,
    margin: Annotated[
        float | None, typer.Option(help="Drop candidates with CE >= pos - margin.")
    ] = None,
    keep: Annotated[int, typer.Option(help="Negatives stored per query.")] = 10,
    min_negatives: Annotated[int, typer.Option(help="Drop queries with fewer negatives.")] = 1,
    val_share: float = 0.05,
) -> None:
    """Final dataset: negatives chosen, split by near-duplicate cluster, leakage-checked, parquet."""
    from collections import Counter

    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.trainset.leakage import HeldOut, check_leaks
    from medrag.trainset.negatives import NegativeRule, select
    from medrag.trainset.split import assign, clusters

    base = OUT / job
    held = HeldOut.load(_held_out_path())
    rows = {r["qid"]: r for r in _kept_after_roundtrip(job, roundtrip_col, roundtrip_k)}
    pairs = {r["qid"]: r for r in pq.read_table(base / "ce_input" / "pairs.parquet").to_pylist()}
    rule = NegativeRule(skip_top, abs_threshold, margin, keep)
    out, scored = [], set()
    drops: Counter = Counter()
    for f in sorted((base / "ce_scores").glob("scores-*.parquet")):
        for sc in pq.read_table(f).to_pylist():
            r, p = rows.get(sc["qid"]), pairs[sc["qid"]]
            scored.add(sc["qid"])
            if r is None:
                continue
            cands = list(zip(p["ranks"][1:], sc["point_ids"][1:], sc["scores"][1:], strict=True))
            kept, dropped = select(cands, sc["scores"][0], rule)
            drops.update(dropped)
            if len(kept) < min_negatives:
                drops["query_without_negatives"] += 1
                continue
            out.append(
                {
                    **r,
                    "positive_point_id": sc["point_ids"][0],
                    "positive_score": sc["scores"][0],
                    "negative_point_ids": [pid for _, pid, _ in kept],
                    "negative_pmids": [pid // 1000 for _, pid, _ in kept],
                    "negative_scores": [s for _, _, s in kept],
                    "negative_ranks": [k for k, _, _ in kept],
                }
            )
    no_scores = len(set(rows) - scored)
    passages = _passages()
    pmids = sorted({r["pmid"] for r in out})
    by_pmid = {p["pmid"]: f"{p['title']} {p['text']}" for p in passages.values()}
    cl = clusters(pmids, [by_pmid[p] for p in pmids])
    side = assign(cl, val_share)
    val_pmids = {p for p, s in side.items() if s == "validation"}
    removed_val_negs = 0
    for r in out:
        r["split"] = side[r["pmid"]]
        if r["split"] == "train":
            keep_idx = [i for i, p in enumerate(r["negative_pmids"]) if p not in val_pmids]
            removed_val_negs += len(r["negative_pmids"]) - len(keep_idx)
            for k in ("negative_point_ids", "negative_pmids", "negative_scores", "negative_ranks"):
                r[k] = [r[k][i] for i in keep_idx]
    out = [r for r in out if r["negative_point_ids"]]
    texts = _chunk_texts(
        {r["positive_point_id"] for r in out} | {p for r in out for p in r["negative_point_ids"]}
    )
    for r in out:
        r["positive"] = texts[r["positive_point_id"]]
        r["negatives"] = [texts[p] for p in r["negative_point_ids"]]
    report = check_leaks(out, held)
    if not report.ok:
        typer.secho(f"LEAK: {report.pmid_leaks[:5]} {report.query_leaks[:5]}", fg="red", err=True)
        raise typer.Exit(1)
    cols = [
        "qid", "split", "style", "query", "chunk_id", "pmid", "positive", "positive_point_id",
        "positive_score", "negatives", "negative_point_ids", "negative_pmids", "negative_scores",
        "negative_ranks", "model",
    ]  # fmt: skip
    final = OUT / "final"
    final.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        part = [{c: r[c] for c in cols} for r in out if r["split"] == split]
        part.sort(key=lambda r: r["qid"])
        table = pa.Table.from_pylist(part)
        pq.write_table(table, final / f"{split}.parquet", compression="zstd")
        # The same rows without passage text (ids only): small enough for a slow upload; the text is
        # rebuilt from the chunk files by point id.
        ids = table.drop_columns(["positive", "negatives"])
        pq.write_table(ids, final / f"{split}_ids.parquet", compression="zstd")
    stats = {
        "rule": rule.__dict__,
        "roundtrip": {"column": roundtrip_col, "k": roundtrip_k},
        "queries_after_roundtrip": len(rows),
        "queries_without_scores": no_scores,
        "candidate_drops": dict(drops),
        "validation_positive_negatives_removed": removed_val_negs,
        "rows": Counter(r["split"] for r in out),
        "papers": Counter(side[p] for p in {r["pmid"] for r in out}),
        "papers_in_shared_clusters": len(pmids) - len(set(cl.values())),
        "styles": {
            s: Counter(r["style"] for r in out if r["split"] == s) for s in ("train", "validation")
        },
        "negatives_per_query": Counter(len(r["negative_point_ids"]) for r in out),
        "leak_check": {
            "pmid_leaks": len(report.pmid_leaks),
            "query_leaks": len(report.query_leaks),
        },
    }
    (final / "stats.json").write_text(json.dumps(stats, indent=1, default=dict))
    typer.echo(json.dumps(stats, indent=1, default=dict))


@app.command()
def push(
    repo: Annotated[str, typer.Option(help="<user>/<name> on the Hugging Face Hub.")],
    kaggle_user: Annotated[
        str | None, typer.Option(help="Also/instead: a private Kaggle dataset.")
    ] = None,
    hub: Annotated[bool, typer.Option(help="Push to the Hugging Face Hub.")] = True,
) -> None:
    """Push data/trainset/final (parquet + card) to PRIVATE dataset repos (HF needs a write token)."""
    import os
    import shutil
    import subprocess

    final = OUT / "final"
    card = Path("docs/TRAINING_DATA_CARD.md")
    if card.exists():
        shutil.copy2(card, final / "README.md")
    if hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(final))
        typer.echo(f"pushed {final} -> https://huggingface.co/datasets/{repo} (private)")
    if kaggle_user:
        name = repo.split("/")[-1]
        meta = {
            "title": name,
            "id": f"{kaggle_user}/{name}",
            "licenses": [{"name": "other"}],
            "description": "MedRAG fine-tuning data, ids only: synthetic queries, positive and hard-negative "
            "chunk point ids with cross-encoder scores; text comes from medrag-chunks (private). "
            "Source: U.S. National Library of Medicine.",
        }
        stage = final.parent / "kaggle_upload"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        for name in ("train_ids.parquet", "validation_ids.parquet", "stats.json", "README.md"):
            if (final / name).exists():
                shutil.copy2(final / name, stage / name)
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
        kaggle = str(Path(".venv/bin/kaggle"))
        status = subprocess.run(
            [kaggle, "datasets", "status", str(meta["id"])], capture_output=True, text=True
        )
        if status.returncode == 0 and "ready" in status.stdout.lower():
            subprocess.run(
                [kaggle, "datasets", "version", "-p", str(stage), "-m", "update"], check=True
            )
        else:
            subprocess.run([kaggle, "datasets", "create", "-p", str(stage)], check=True)
        typer.echo(f"pushed {stage} -> kaggle.com/datasets/{meta['id']} (private)")


@app.command("ce-score-local")
def ce_score_local(
    job: str = "full",
    limit: Annotated[int, typer.Option(help="Only the first N queries (a random order).")] = 200,
    device: str = "cpu",
) -> None:
    """Score a few queries' pairs with MedCPT on this machine (same output format as the Kaggle job)."""
    import random

    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.rerank.reranker import CrossEncoderReranker

    base = OUT / job
    pairs = pq.read_table(base / "ce_input" / "pairs.parquet").to_pylist()
    random.Random(0).shuffle(pairs)
    pairs = pairs[:limit]
    t = pq.read_table(base / "ce_input" / "texts.parquet")
    texts = dict(zip(t.column("point_id").to_pylist(), t.column("text").to_pylist(), strict=True))
    ce = CrossEncoderReranker("ncbi/MedCPT-Cross-Encoder", device=device, batch_size=32)
    out_dir = base / "ce_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i, p in enumerate(pairs, start=1):
        s = ce.score(p["query"], [texts[x] for x in p["point_ids"]])
        rows.append({"qid": p["qid"], "point_ids": p["point_ids"], "scores": s.tolist()})
        if i % 20 == 0:
            typer.echo(f"{i}/{len(pairs)} queries, {time.time() - t0:.0f} s")
    pq.write_table(pa.Table.from_pylist(rows), out_dir / "scores-00000.parquet")
    n = sum(len(r["point_ids"]) for r in rows)
    typer.echo(f"{n:,} pairs in {time.time() - t0:.0f} s on {device}")
