"""Compare chunking strategies on the corpus: chunk counts, sizes and text lost to truncation.

Strategies (token counts use the embedding model's tokenizer, without its two special tokens):

* ``whole``: one chunk per document; the model cuts anything past 510 tokens.
* ``split-long`` (what ``medrag chunk`` does): whole when it fits, else sentence windows that fit.
* ``fixed-256``: windows of 256 tokens with 32 tokens of overlap, title prepended to each.
* ``sentences-3``: windows of 3 sentences, moving 2 sentences at a time, title prepended to each.

Usage: uv run python scripts/chunk_stats.py [data/corpus] [--limit N]
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from medrag.index.chunk import (
    ChunkConfig,
    chunk_document,
    embed_text,
    hf_token_counter,
    split_sentences,
)
from medrag.ingest.build import read_corpus

BUDGET = 510


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", nargs="?", default="data/corpus", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    count = hf_token_counter()
    cfg = ChunkConfig()
    sizes: dict[str, list[int]] = {
        k: [] for k in ("whole", "split-long", "fixed-256", "sentences-3")
    }
    lost = 0
    total = 0
    docs = 0
    start = time.perf_counter()
    for batch in read_corpus(args.corpus, ["pmid", "title", "abstract"]):
        rows = batch.to_pylist()
        if args.limit:
            rows = rows[: args.limit - docs]
        whole = count([embed_text(r["title"], r["abstract"]) for r in rows])
        titles = count([r["title"] for r in rows])
        for r, w, t in zip(rows, whole, titles, strict=True):
            total += w
            sizes["whole"].append(min(w, BUDGET))
            lost += max(0, w - BUDGET)
            chunks = chunk_document(
                r["pmid"], r["title"], r["abstract"], count, cfg, whole_tokens=w
            )
            sizes["split-long"].extend(c.n_tokens for c in chunks)
            body = w - t
            n_fixed = max(1, math.ceil(max(body - 32, 1) / (256 - 32)))
            sizes["fixed-256"].extend([min(256, body) + t] * n_fixed)
            n_sent = len(split_sentences(r["abstract"]))
            n_win = max(1, math.ceil(max(n_sent - 1, 1) / 2))
            sizes["sentences-3"].extend([t + round(body * min(3, n_sent) / max(n_sent, 1))] * n_win)
        docs += len(rows)
        if args.limit and docs >= args.limit:
            break

    print(
        f"documents: {docs:,}  title+abstract tokens: {total:,}  ({time.perf_counter() - start:.0f}s)"
    )
    print(f"whole: tokens cut off past {BUDGET}: {lost:,} ({lost / total:.1%} of all text)")
    print()
    print("| strategy | chunks | chunks per doc | median tokens | p95 tokens | tokens to embed |")
    print("|---|---|---|---|---|---|")
    for name, s in sizes.items():
        a = np.array(s)
        print(
            f"| {name} | {len(a):,} | {len(a) / docs:.2f} | {int(np.median(a))} | "
            f"{int(np.percentile(a, 95))} | {int(a.sum()):,} |"
        )
    print("\nfixed-256 and sentences-3 sizes are estimated from counts, not built chunk by chunk.")


if __name__ == "__main__":
    main()
