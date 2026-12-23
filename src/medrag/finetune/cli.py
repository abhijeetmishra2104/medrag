"""``medrag finetune``: build the golden evaluation pool and summarise fine-tuning runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from medrag.config import load_settings
from medrag.eval.golden import load_golden, load_qrels
from medrag.finetune.data import EvalSet, chunk_files

app = typer.Typer(help="Fine-tuning helpers: evaluation pool, run summaries.", no_args_is_help=True)

FT = Path("data/finetune")


@app.command()
def pool(
    split: str = "dev",
    depth: int = 100,
    golden: Path = Path("eval/golden/golden_v1.jsonl"),
    qrels: Path = Path("eval/golden/qrels_v1.jsonl"),
    out: Path = FT / "golden_dev_pool.json",
) -> None:
    """Golden questions of one split with the chunks each model will rank.

    Pool per question = baseline dense top ``depth`` + BM25 top ``depth`` + every chunk of every paper
    labelled for that question (relevant or not), so all known-relevant papers can be found by any model.
    """
    import pyarrow.parquet as pq

    from medrag.trainset import candidates

    settings = load_settings()
    items = [i for i in load_golden(golden) if i.split == split and i.answerable]
    qr = load_qrels(qrels)
    items = [i for i in items if any(g >= 1 for g in qr.get(i.id, {}).values())]
    cand_dir = FT / f"golden_{split}_candidates"
    candidates.run(
        [{"qid": i.id, "query": i.question} for i in items], cand_dir, settings, depth=depth
    )
    cands = candidates.load(cand_dir)

    labelled = {int(p) for i in items for p in qr.get(i.id, {})}
    chunks_of: dict[int, list[int]] = {}
    for f in chunk_files(settings.index.chunks_dir):
        t = pq.read_table(f, columns=["point_id", "pmid"])
        for pid, pmid in zip(t.column(0).to_pylist(), t.column(1).to_pylist(), strict=True):
            if int(pmid) in labelled:
                chunks_of.setdefault(int(pmid), []).append(int(pid))

    pool: dict[str, list[int]] = {}
    es = EvalSet(f"golden_{split}_pool", {i.id: i.question for i in items}, pool=pool)
    for i in items:
        c = cands[i.id]
        ids = list(dict.fromkeys([*c["dense_ids"], *c["bm25_ids"]]))
        for pmid in qr.get(i.id, {}):
            ids.extend(chunks_of.get(int(pmid), []))
        ids = list(dict.fromkeys(ids))
        pool[i.id] = ids
        es.grades[i.id] = {int(p): int(g) for p, g in qr.get(i.id, {}).items()}
        for p in ids:
            es.pmid_of[p] = p // 1000
    out.parent.mkdir(parents=True, exist_ok=True)
    es.save(out)
    sizes = [len(v) for v in pool.values()]
    typer.echo(
        f"{len(items)} {split} questions, pool {min(sizes)}-{max(sizes)} chunks per question, "
        f"{len(es.pmid_of):,} distinct chunks -> {out}"
    )


@app.command("rerank-set")
def rerank_set(
    split: str = "dev",
    depth: int = 30,
    alpha: float = 0.6,
    pool_file: Annotated[
        Path | None, typer.Option(help="pool built by `pool` (default by split)")
    ] = None,
    out: Path | None = None,
) -> None:
    """Each golden question's first-stage top ``depth`` chunks (default hybrid: weighted fusion of the
    baseline dense and BM25 top 100), for scoring rerankers. Reuses the candidates saved by ``pool``."""
    from medrag.index.hybrid import weighted
    from medrag.trainset import candidates

    pool_file = pool_file or FT / f"golden_{split}_pool.json"
    out = out or FT / f"golden_{split}_rerank{depth}.json"
    d = json.loads(pool_file.read_text())
    cands = candidates.load(FT / f"golden_{split}_candidates")
    pool: dict[str, list[int]] = {}
    es = EvalSet(f"golden_{split}_rerank", d["queries"], pool=pool)
    for q in d["queries"]:
        c = cands[q]
        dense = list(zip(c["dense_ids"], c["dense_scores"], strict=True))
        bm25 = list(zip(c["bm25_ids"], c["bm25_scores"], strict=True))
        top = [int(pid) for pid, _ in weighted(dense, bm25, alpha)[:depth]]
        pool[q] = top
        es.grades[q] = {int(p): int(g) for p, g in d["grades"][q].items()}
        for p in top:
            es.pmid_of[p] = p // 1000
    es.save(out)
    typer.echo(f"{len(es.queries)} {split} questions x {depth} chunks -> {out}")


@app.command()
def summary(
    runs: Annotated[Path, typer.Argument(help="folder with <run>/metrics.json")] = FT / "runs",
) -> None:
    """One table of every run: validation and golden-pool scores, time, steps."""
    rows = []
    for f in sorted(runs.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        v, g = m["scores"]["validation"], m["scores"]["golden_dev_pool"]
        c = m["config"]
        t = c["train"]
        rows.append(
            f"| {c['name']} | {c['loss'] if t else '—'} | {c['hard_negatives'] if t else '—'} "
            f"| {c['batch_size'] if t else '—'} | {m.get('train_rows', '—')} "
            f"| {v['ndcg@10']:.4f} | {v['recall@10']:.4f} | {g['ndcg@10']:.4f} | {g['recall@10']:.4f} "
            f"| {g['recall@20']:.4f} | {m.get('steps_done', '—')} | {m.get('train_seconds', '—')} "
            f"| {m.get('peak_gpu_gb', '—')} |"
        )
    typer.echo(
        "| Run | Loss | Hard neg. | Batch | Train rows | Val nDCG@10 | Val R@10 | Golden dev pool nDCG@10 "
        "| Pool R@10 | Pool R@20 | Steps | Train s | Peak GPU GB |\n|" + "---|" * 13
    )
    typer.echo("\n".join(rows))
    for f in sorted(runs.glob("*/error.txt")):
        typer.echo(f"{f.parent.name}: FAILED {f.read_text()[:200]}")
