# ruff: noqa: E501  (long report lines are easier to read unwrapped)
"""Tune the reranker on the golden set's DEV split, from cached first-stage candidates (scripts/retrieval_sweep.py).

    uv run python scripts/rerank_sweep.py score MODEL [MODEL ...]   # re-score candidates, cache per model
    uv run python scripts/rerank_sweep.py unjudged|pool [--only PREFIXES] [--split dev|test]
    uv run python scripts/rerank_sweep.py table                      # dev metric table, every setting
    uv run python scripts/rerank_sweep.py compare A B [B ...] [--metric ndcg@10]   # paired, dev
    uv run python scripts/rerank_sweep.py latency MODEL [MODEL ...]  # ms per query at each depth

First stages: ``dense`` (top 100 chunks) and ``hybrid`` (weighted fusion, alpha 0.6, 100 + 100 candidates,
top 100 of the merged list). Each model scores the union of both lists once (``artifacts/s07/scores_<model>.npz``),
so every (first stage, model, depth) setting is computed from the cache: rerank the first ``depth`` chunks of
that first stage, keep their order after the reranked part. Setting names: ``<stage>`` (no reranker) or
``<stage>+<model-short>@<depth>``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import retrieval_sweep as rs

from medrag.eval.golden import load_golden, load_qrels
from medrag.eval.metrics import retrieval_scores
from medrag.eval.stats import paired_bootstrap
from medrag.index.hybrid import weighted

OUT = Path("artifacts/s07")
DEPTHS = (10, 20, 30, 50, 100)
FIRST = 100
SHORT = {
    "cross-encoder/ms-marco-MiniLM-L6-v2": "minilm",
    "BAAI/bge-reranker-base": "bge",
    "ncbi/MedCPT-Cross-Encoder": "medcpt",
}


def first_stages() -> dict[str, dict[str, list[int]]]:
    """Chunk point ids per question for each first stage, best first."""
    cands = rs.load_cands()
    sparse = cands[json.loads(rs.CHOSEN.read_text())["bm25"]]
    dense = cands["dense"]
    return {
        "dense": {q: [p for p, _ in dense[q][:FIRST]] for q in dense},
        "hybrid": {
            q: [p for p, _ in weighted(dense[q][:100], sparse[q][:100], 0.6)[:FIRST]] for q in dense
        },
    }


def chunk_texts(ids: set[int]) -> dict[int, str]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out: dict[int, str] = {}
    want = list(ids)
    for f in sorted(Path("data/chunks").glob("part-*.parquet")):
        t = pq.read_table(f, columns=["point_id", "title", "text"])
        t = t.filter(pc.is_in(t["point_id"], value_set=__import__("pyarrow").array(want)))
        for pid, title, text in zip(
            *(t[c].to_pylist() for c in ("point_id", "title", "text")), strict=True
        ):
            out[int(pid)] = f"{title} {text}".strip()
    return out


def candidate_texts(need: dict[str, list[int]]) -> dict[int, str]:
    """Texts of every candidate chunk, read once from the chunk files and cached as JSON (about 40 MB), so
    the scoring process does not hold the whole chunk table in memory next to the model."""
    path = OUT / "cand_texts.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    texts = chunk_texts({p for ids in need.values() for p in ids})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(texts))
    return texts


def score(models: list[str], device: str | None = None, batch_size: int = 8) -> None:
    """Score every (question, candidate) pair per model. Progress is appended to a ``.partial.jsonl`` file,
    so a stalled or killed run resumes where it stopped."""
    from medrag.rerank.reranker import CrossEncoderReranker

    stages = first_stages()
    items = load_golden(rs.GOLDEN)
    need = {
        q.id: list(dict.fromkeys(stages["hybrid"][q.id] + stages["dense"][q.id])) for q in items
    }
    texts = candidate_texts(need)
    for m in models:
        import torch

        partial = OUT / f"scores_{SHORT[m]}.partial.jsonl"
        done = {}
        if partial.exists():
            for line in partial.read_text().splitlines():
                r = json.loads(line)
                done[r["id"]] = r
        reranker = CrossEncoderReranker(m, device=device, batch_size=batch_size)
        reranker.score(items[0].question, [texts[need[items[0].id][0]]])  # warm-up
        t0, n_new = time.perf_counter(), 0
        with partial.open("a") as f:
            for item in items:
                if item.id in done:
                    continue
                ids = need[item.id]
                sc = reranker.score(item.question, [texts[p] for p in ids])
                done[item.id] = {"id": item.id, "ids": ids, "scores": [float(x) for x in sc]}
                f.write(json.dumps(done[item.id]) + "\n")
                f.flush()
                n_new += 1
                if n_new % 10 == 0 and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                if len(done) % 25 == 0:
                    print(
                        f"  {SHORT[m]}: {len(done)}/{len(items)} questions, {time.perf_counter() - t0:.0f} s",
                        flush=True,
                    )
        arrays = {}
        for q, r in done.items():
            arrays[f"{q}|ids"] = np.array(r["ids"], dtype=np.int64)
            arrays[f"{q}|scores"] = np.array(r["scores"], dtype=np.float32)
        np.savez_compressed(OUT / f"scores_{SHORT[m]}.npz", **arrays)
        partial.unlink()
        print(
            f"{m}: {sum(len(v) for v in need.values())} pairs, {n_new} questions scored now in {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
        del reranker


def load_scores(short: str) -> dict[str, dict[int, float]]:
    z = np.load(OUT / f"scores_{short}.npz")
    out: dict[str, dict[int, float]] = {}
    for f in z.files:
        if f.endswith("|ids"):
            q = f[:-4]
            out[q] = dict(zip(z[f].tolist(), z[f"{q}|scores"].tolist(), strict=True))
    return out


def reranked(ids: list[int], scores: dict[int, float], depth: int) -> list[int]:
    head, tail = ids[:depth], ids[depth:]
    order = sorted(range(len(head)), key=lambda i: (-scores[head[i]], i))
    return [head[i] for i in order] + tail


def settings() -> dict[str, dict[str, list[int]]]:
    """Paper rankings (depth 20) for every setting."""
    stages = first_stages()
    out = {
        name: {q: rs.papers([(p, 0.0) for p in ids]) for q, ids in st.items()}
        for name, st in stages.items()
    }
    for short in SHORT.values():
        if not (OUT / f"scores_{short}.npz").exists():
            continue
        sc = load_scores(short)
        for stage, st in stages.items():
            for d in DEPTHS:
                out[f"{stage}+{short}@{d}"] = {
                    q: rs.papers([(p, 0.0) for p in reranked(ids, sc[q], d)])
                    for q, ids in st.items()
                }
    return out


def unjudged(
    only: str | None = None, split: str | None = None, depth: int = 10
) -> dict[str, list[int]]:
    ranks = settings()
    if only:
        ranks = {n: r for n, r in ranks.items() if n.startswith(tuple(only.split(",")))}
    qrels = load_qrels(rs.QRELS)
    need: dict[str, set[int]] = defaultdict(set)
    for item in rs.pooled_items():
        if split and item.split != split:
            continue
        have = qrels.get(item.id, {})
        for per_q in ranks.values():
            need[item.id].update(p for p in per_q.get(item.id, [])[:depth] if p not in have)
    out = {q: sorted(ps) for q, ps in need.items() if ps}
    print(
        f"{len(ranks)} settings; {sum(map(len, out.values()))} unjudged papers in a top {depth}, {len(out)} questions"
    )
    return out


def pool(only: str | None = None, split: str | None = None) -> None:
    from medrag.config import load_settings
    from medrag.eval.golden import append_labels, load_labels, to_qrels
    from medrag.eval.judge import Judge
    from medrag.eval.pool import label_missing
    from medrag.llm import build_client

    todo = unjudged(only, split)
    s = load_settings()
    s.llm.providers["nvidia"].requests_per_minute = 15
    judge = Judge(build_client(s, "nvidia", with_fallback=False))
    items = [i for i in rs.pooled_items() if i.id in todo]
    _, stats = label_missing(items, todo, to_qrels(load_labels(rs.QRELS)), judge, Path("data/corpus"),
                             on_labels=lambda labels: append_labels(labels, rs.QRELS))  # fmt: skip
    print(f"judge: {stats}")


def _dev_items(qrels, split="dev"):
    return [
        i
        for i in load_golden(rs.GOLDEN)
        if i.split == split and i.answerable and any(g > 0 for g in qrels.get(i.id, {}).values())
    ]


def table() -> None:
    ranks = settings()
    qrels = load_qrels(rs.QRELS)
    items = _dev_items(qrels)
    rows = []
    for name, per_q in ranks.items():
        vals = defaultdict(list)
        for i in items:
            for k, v in retrieval_scores(per_q[i.id], qrels[i.id]).items():
                vals[k].append(v)
        rows.append((name, {k: statistics.mean(v) for k, v in vals.items()}))
    rows.sort(key=lambda r: -r[1]["ndcg@10"])
    print(f"dev, n={len(items)}")
    print(
        f"{'setting':24s} {'nDCG@10':>8s} {'R@10':>6s} {'R@20':>6s} {'MRR':>6s} {'hit@1':>6s} {'judged':>6s}"
    )
    for name, m in rows:
        print(f"{name:24s} {m['ndcg@10']:8.4f} {m['recall@10']:6.3f} {m['recall@20']:6.3f} {m['mrr@10']:6.3f} "
              f"{m['hit@1']:6.3f} {m['judged@10']:6.3f}")  # fmt: skip


def compare(a: str, bs: list[str], metric: str, split: str = "dev") -> None:
    ranks = settings()
    qrels = load_qrels(rs.QRELS)
    items = _dev_items(qrels, split)
    base = [retrieval_scores(ranks[a][i.id], qrels[i.id])[metric] for i in items]
    for b in bs:
        other = [retrieval_scores(ranks[b][i.id], qrels[i.id])[metric] for i in items]
        c = paired_bootstrap(base, other)
        print(f"{b} vs {a} [{metric}, n={c.n}]: {c.mean_a:.4f} -> {c.mean_b:.4f}, {c.diff.mean:+.4f} "
              f"[{c.diff.low:+.4f}, {c.diff.high:+.4f}] p={c.p_value:.4f} better {c.wins} / worse {c.losses}")  # fmt: skip


def latency(models: list[str], n_questions: int = 60, depths: tuple[int, ...] = DEPTHS) -> None:
    """Reranking time per query at each depth, on real hybrid candidates (texts already in memory)."""
    from medrag.rerank.reranker import CrossEncoderReranker

    stages = first_stages()
    items = load_golden(rs.GOLDEN)[:n_questions]
    texts = candidate_texts({})  # cached by the score step; every hybrid candidate is in it
    out = {}
    for m in models:
        r = CrossEncoderReranker(m)
        for i in items[:5]:
            r.score(i.question, [texts[p] for p in stages["hybrid"][i.id][:20]])
        for d in depths:
            times = []
            for i in items:
                t0 = time.perf_counter()
                r.score(i.question, [texts[p] for p in stages["hybrid"][i.id][:d]])
                times.append(1000 * (time.perf_counter() - t0))
            times.sort()
            free = (
                subprocess.run(["memory_pressure"], capture_output=True, text=True)
                .stdout.strip()
                .splitlines()[-1]
            )
            out[f"{SHORT[m]}@{d}"] = {"p50_ms": round(statistics.median(times), 1),
                                      "p95_ms": round(times[round(0.95 * (len(times) - 1))], 1),
                                      "n": len(times), "device": r.device, "memory": free.split(": ")[-1] + " free"}  # fmt: skip
            print(SHORT[m], d, out[f"{SHORT[m]}@{d}"], flush=True)
    path = OUT / "rerank_latency.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **out}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["score", "unjudged", "pool", "table", "compare", "latency"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--only")
    ap.add_argument("--split")
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--device")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--depths", default=",".join(map(str, DEPTHS)))
    a = ap.parse_args()
    if a.step == "score":
        score(a.names, a.device, a.batch_size)
    elif a.step == "unjudged":
        unjudged(a.only, a.split)
    elif a.step == "pool":
        pool(a.only, a.split)
    elif a.step == "table":
        table()
    elif a.step == "compare":
        compare(a.names[0], a.names[1:], a.metric, a.split or "dev")
    else:
        latency(a.names, a.n, tuple(int(x) for x in a.depths.split(",")))
