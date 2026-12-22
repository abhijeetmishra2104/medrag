"""Fill the LLM cache with query rewrites for golden questions, several calls at a time.

    uv run python scripts/precompute_rewrites.py --split dev --mode rewrite --mode hyde --mode multi

Calls are slow on the free tier (about a minute each) but independent, so a thread pool runs them in
parallel under the provider's requests-per-minute limit. Later evaluation runs read the same cache.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from medrag.config import load_settings
from medrag.eval.golden import load_golden
from medrag.llm import build_client
from medrag.query.rewrite import LLMQueryWriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--mode", action="append", choices=["rewrite", "hyde", "multi"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    s = load_settings()
    writer = LLMQueryWriter(build_client(s, s.retrieval.query.llm_provider, with_fallback=False))
    items = [
        i for i in load_golden(Path("eval/golden/golden_v1.jsonl")) if a.split in ("all", i.split)
    ]
    jobs = [(m, i.question) for m in a.mode for i in items]
    t0, done, failed = time.perf_counter(), 0, 0
    with ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(getattr(writer, m), q): (m, q) for m, q in jobs}
        for f in as_completed(futures):
            done += 1
            if f.exception() is not None:
                failed += 1
            if done % 25 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - t0
                print(f"{done}/{len(jobs)} done, {failed} failed, {elapsed:.0f} s", flush=True)


if __name__ == "__main__":
    main()
