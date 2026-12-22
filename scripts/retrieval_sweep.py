"""Tune keyword and hybrid search on the golden set's DEV split (test is never looked at here).

    uv run python scripts/retrieval_sweep.py candidates      # search every question once, cache hit lists
    uv run python scripts/retrieval_sweep.py unjudged        # how many top-10 papers have no label yet
    uv run python scripts/retrieval_sweep.py pool            # judge them (NVIDIA), append to the qrels
    uv run python scripts/retrieval_sweep.py score [--split dev]   # metric tables for every setting
    uv run python scripts/retrieval_sweep.py choose bm25:bio:k1=..:b=..   # fix BM25; then fusion settings
                                                              # are added to unjudged / pool / score

Step 1 asks each search for its 200 best chunks per question (dense from Qdrant; BM25 for each tokenizer
variant and k1/b pair) and stores (point id, score) arrays in ``artifacts/s06/candidates.npz``. Everything
after that, including every fusion setting and candidate depth, is computed from those lists in seconds.
Rankings are at paper level (a paper's first chunk counts), as in the harness. Unjudged papers in any
setting's top 10 are judged with the same judge and prompt as the golden set (``label_missing``), so no
setting is punished for finding papers that the dense-only pool never saw.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from medrag.eval.golden import load_golden, load_qrels
from medrag.eval.metrics import dedupe, retrieval_scores
from medrag.index.chunk import MAX_CHUNKS_PER_DOC
from medrag.index.hybrid import rrf, weighted

OUT = Path("artifacts/s06")
CANDS = OUT / "candidates.npz"
CHOSEN = OUT / "chosen_bm25.json"
GOLDEN = Path("eval/golden/golden_v1.jsonl")
QRELS = Path("eval/golden/qrels_v1.jsonl")
VARIANTS = ("plain", "stem", "bio_nostem", "bio")
K1S = (0.6, 0.9, 1.2, 1.5, 2.0)
BS = (0.3, 0.4, 0.6, 0.75, 0.9)
FETCH = 200
RRF_CS = (1, 5, 10, 20, 30, 60, 100)
ALPHAS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
DEPTHS = (10, 20, 50, 100, 200)


def bm25_settings() -> list[tuple[str, float, float]]:
    """Every tokenizer variant at Lucene's defaults, plus the k1 x b grid for every variant."""
    out = {(v, 1.2, 0.75) for v in VARIANTS}
    out |= {(v, k1, b) for v in VARIANTS for k1 in K1S for b in BS}
    return sorted(out)


def key(v: str, k1: float, b: float) -> str:
    return f"bm25:{v}:k1={k1}:b={b}"


def candidates() -> None:
    import numpy as np

    from medrag.config import load_settings
    from medrag.index.retriever import build_dense_retriever
    from medrag.index.sparse import BM25Index, BM25Params

    settings = load_settings()
    items = load_golden(GOLDEN)
    qids = [i.id for i in items]
    arrays: dict[str, np.ndarray] = {}
    timing: dict[str, list[float]] = defaultdict(list)

    def store(name: str, rows: list[list[tuple[int, float]]]) -> None:
        ids = np.full((len(rows), FETCH), -1, dtype=np.int64)
        sc = np.zeros((len(rows), FETCH), dtype=np.float32)
        for r, hits in enumerate(rows):
            for c, (pid, score) in enumerate(hits[:FETCH]):
                ids[r, c], sc[r, c] = pid, score
        arrays[f"{name}|ids"], arrays[f"{name}|scores"] = ids, sc

    dense = build_dense_retriever(settings)
    dense.search_ids(items[0].question, FETCH)  # warm up the encoder
    rows = []
    for item in items:
        t0 = time.perf_counter()
        rows.append(dense.search_ids(item.question, FETCH))
        timing["dense"].append(time.perf_counter() - t0)
    store("dense", rows)
    for v in VARIANTS:
        index = BM25Index.load(settings.retrieval.sparse.index_dir / v)
        for _, k1, b in [x for x in bm25_settings() if x[0] == v]:
            name, params, rows = key(v, k1, b), BM25Params(k1, b), []
            for item in items:
                t0 = time.perf_counter()
                rows.append(index.top(item.question, FETCH, params))
                timing[name].append(time.perf_counter() - t0)
            store(name, rows)
        print(f"  {v}: done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CANDS, qids=np.array(qids), **arrays)
    (OUT / "candidate_timing.json").write_text(json.dumps(
        {k: {"p50_ms": round(1000 * statistics.median(t), 2),
             "p95_ms": round(1000 * sorted(t)[int(0.95 * (len(t) - 1))], 2), "n": len(t)}
         for k, t in timing.items()}, indent=1))  # fmt: skip
    print(f"wrote {CANDS}: {len(arrays) // 2} methods x {len(items)} questions")


def load_cands() -> dict[str, dict[str, list[tuple[int, float]]]]:
    import numpy as np

    z = np.load(CANDS)
    qids = [str(q) for q in z["qids"]]
    out: dict[str, dict[str, list[tuple[int, float]]]] = {}
    for f in z.files:
        if f.endswith("|ids"):
            name = f[:-4]
            ids, sc = z[f], z[f"{name}|scores"]
            out[name] = {
                q: [(int(p), float(s)) for p, s in zip(ids[r], sc[r], strict=True) if p >= 0]
                for r, q in enumerate(qids)
            }
    return out


def papers(hits: list[tuple[int, float]], depth: int = 20) -> list[int]:
    return [int(p) for p in dedupe(int(pid) // MAX_CHUNKS_PER_DOC for pid, _ in hits)][:depth]


def methods(cands: dict) -> dict[str, dict[str, list[int]]]:
    """Paper rankings (depth 20) for every single search; fused ones once a BM25 setting is chosen."""
    out = {name: {q: papers(h) for q, h in per_q.items()} for name, per_q in cands.items()}
    if not CHOSEN.exists():
        return out
    sname = json.loads(CHOSEN.read_text())["bm25"]
    dense, sparse = cands["dense"], cands[sname]
    for depth in DEPTHS:
        for c in RRF_CS:
            out[f"rrf:c={c}:depth={depth}"] = {
                q: papers(rrf([dense[q][:depth], sparse[q][:depth]], c)) for q in dense
            }
        for a in ALPHAS:
            out[f"weighted:alpha={a}:depth={depth}"] = {
                q: papers(weighted(dense[q][:depth], sparse[q][:depth], a)) for q in dense
            }
    return out


def choose(name: str) -> None:
    if name not in load_cands():
        raise SystemExit(f"unknown setting {name!r}")
    CHOSEN.write_text(json.dumps({"bm25": name}))
    print(f"fusion settings will use {name}")


def pooled_items():
    return [
        i
        for i in load_golden(GOLDEN)
        if i.qtype != "personal_advice" and i.origin.get("variant") != "fictional"
    ]


def unjudged(
    pool_depth: int = 10, only: str | None = None, split: str | None = None
) -> dict[str, list[int]]:
    """Unlabelled papers in some setting's top ``pool_depth``. ``only``: setting-name prefix(es), comma
    separated (e.g. ``bm25:bio:,rrf:``); ``split``: dev or test (default both)."""
    ranks = methods(load_cands())
    if only:
        prefixes = tuple(only.split(","))
        ranks = {n: r for n, r in ranks.items() if n.startswith(prefixes) or n == "dense"}
    qrels = load_qrels(QRELS)
    need: dict[str, set[int]] = defaultdict(set)
    for item in pooled_items():
        if split and item.split != split:
            continue
        have = qrels.get(item.id, {})
        for per_q in ranks.values():
            need[item.id].update(p for p in per_q.get(item.id, [])[:pool_depth] if p not in have)
    out = {q: sorted(ps) for q, ps in need.items() if ps}
    total = sum(len(v) for v in out.values())
    print(
        f"{len(ranks)} settings; {total} unjudged papers in some top {pool_depth}, over {len(out)} questions"
    )
    return out


def pool(only: str | None = None, split: str | None = None) -> None:
    from medrag.config import load_settings
    from medrag.eval.golden import append_labels, load_labels, to_qrels
    from medrag.eval.judge import Judge
    from medrag.eval.pool import label_missing
    from medrag.llm import build_client

    todo = unjudged(only=only, split=split)
    settings = load_settings()
    settings.llm.providers[
        "nvidia"
    ].requests_per_minute = 15  # 30/min gives HTTP 429 on long prompts
    judge = Judge(build_client(settings, "nvidia", with_fallback=False))
    qrels = to_qrels(load_labels(QRELS))
    done = 0

    def save(labels):
        nonlocal done
        append_labels(labels, QRELS)
        done += 1
        if done % 25 == 0:
            print(f"  {done} judge calls", flush=True)

    items = [i for i in pooled_items() if i.id in todo]
    _, stats = label_missing(items, todo, qrels, judge, Path("data/corpus"),
                             on_labels=save)  # fmt: skip
    print(f"judge: {stats}")


def score(split: str = "dev") -> None:
    if split != "dev":
        raise SystemExit("tuning reads the dev split only; report test with `medrag eval`")
    ranks = methods(load_cands())
    qrels = load_qrels(QRELS)
    items = [
        i for i in load_golden(GOLDEN) if i.split == split and i.answerable and qrels.get(i.id)
    ]
    rows = []
    for name, per_q in ranks.items():
        vals = defaultdict(list)
        for item in items:
            grades = qrels[item.id]
            if not any(g > 0 for g in grades.values()):
                continue
            for k, v in retrieval_scores(per_q[item.id], grades).items():
                vals[k].append(v)
        rows.append({"method": name, "n": len(vals["ndcg@10"]),
                     **{k: round(statistics.mean(v), 4) for k, v in vals.items()}})  # fmt: skip
    rows.sort(key=lambda r: -r["ndcg@10"])
    (OUT / f"scores_{split}.json").write_text(json.dumps(rows, indent=1))
    print(
        f"{'method':48s} {'n':>4s} {'nDCG@10':>8s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'judged':>6s}"
    )
    for r in rows:
        print(
            f"{r['method']:48s} {r['n']:4d} {r['ndcg@10']:8.4f} {r['recall@10']:6.3f} "
            f"{r['recall@20']:6.3f} {r['mrr@10']:6.3f} {r['judged@10']:6.3f}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["candidates", "unjudged", "pool", "score", "choose"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--split", default=None, help="dev or test (score: dev only)")
    ap.add_argument("--only", default=None, help="setting-name prefixes, comma separated")
    a = ap.parse_args()
    if a.step == "choose":
        choose(a.name)
    elif a.step == "candidates":
        candidates()
    elif a.step == "unjudged":
        unjudged(only=a.only, split=a.split)
    elif a.step == "pool":
        pool(only=a.only, split=a.split)
    else:
        score(a.split or "dev")
