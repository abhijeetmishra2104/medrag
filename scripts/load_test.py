"""Load test for the HTTP service: throughput and p50/p95/p99 latency, overall and per pipeline stage.

Scenarios (each at several concurrency levels):

- ``search``: ``POST /search`` (embedding + hybrid retrieval + reranking; no language model).
- ``ask-cached``: ``POST /ask`` for questions already in the answer cache (the cache path end to end).
- ``ask``: ``POST /ask`` with new questions (retrieval + a real language-model call). This spends free
  quota, so it runs once at a small concurrency with ``--ask-questions`` questions.

Start the service with a high rate limit, and without the language-model disk cache (so ``ask`` measures
real model calls), for example::

    MEDRAG_SERVE__RATE_PER_MINUTE=100000 MEDRAG_SERVE__RATE_BURST=1000 MEDRAG_SERVE__LLM_DISK_CACHE=false \
        medrag serve --port 8077

Then: ``uv run python scripts/load_test.py --url http://127.0.0.1:8077 --out artifacts/load_test.json``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np


def pct(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values)
    return {
        "n": len(values),
        "mean": round(float(a.mean()), 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "p99": round(float(np.percentile(a, 99)), 1),
    }


async def one_search(client: httpx.AsyncClient, q: str) -> tuple[float, dict]:
    t0 = time.perf_counter()
    r = await client.post("/search", json={"question": q, "k": 10})
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000, r.json()["timings_ms"]


async def one_ask(client: httpx.AsyncClient, q: str) -> tuple[float, dict]:
    """Streams one answer; returns wall time and the service's stage timings plus time to first byte
    of the answer (first ``token`` event, or ``done`` for cached answers)."""
    t0 = time.perf_counter()
    first = None
    done: dict = {}
    async with client.stream("POST", "/ask", json={"question": q}) as r:
        r.raise_for_status()
        event = None
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                if event in ("token", "done") and first is None:
                    first = (time.perf_counter() - t0) * 1000
                if event == "done":
                    done = json.loads(line[6:])
                elif event == "error":
                    raise RuntimeError(line[6:])
    t = dict(done.get("timings_ms", {}))
    if done.get("cache") != "miss":
        t = {"served": done.get("served_ms", 0.0)}
    t["client_first_byte"] = first or 0.0
    t["status:" + str(done.get("status"))] = 1
    return (time.perf_counter() - t0) * 1000, t


async def scenario(url: str, kind: str, questions: list[str], concurrency: int, total: int) -> dict:
    fn = one_search if kind == "search" else one_ask
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(total):
        queue.put_nowait(questions[i % len(questions)])
    walls: list[float] = []
    stages: dict[str, list[float]] = defaultdict(list)
    errors = []

    async def worker(client: httpx.AsyncClient) -> None:
        while True:
            try:
                q = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                wall, timings = await fn(client, q)
            except Exception as exc:  # count, keep going
                errors.append(f"{type(exc).__name__}: {exc}"[:200])
                continue
            walls.append(wall)
            for k, v in timings.items():
                stages[k].append(v)

    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=url, timeout=300) as client:
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    elapsed = time.perf_counter() - t0
    statuses = {k[7:]: len(v) for k, v in stages.items() if k.startswith("status:")}
    return {
        "scenario": kind,
        "concurrency": concurrency,
        "requests": total,
        "ok": len(walls),
        "errors": len(errors),
        "error_examples": errors[:3],
        "seconds": round(elapsed, 2),
        "throughput_rps": round(len(walls) / elapsed, 3),
        "latency_ms": pct(walls),
        "stages_ms": {k: pct(v) for k, v in sorted(stages.items()) if not k.startswith("status:")},
        "statuses": statuses,
    }


def golden_questions(path: Path) -> list[str]:
    """Golden questions the system is expected to answer (not the refusal or unanswerable probes)."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("expected") == "answer" and row.get("question"):
                out.append(row["question"])
    return out


def table(results: list[dict]) -> str:
    lines = [
        "| Scenario | Concurrency | Requests | Errors | Throughput (req/s) | p50 ms | p95 ms | p99 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lat = r["latency_ms"]
        lines.append(
            f"| {r['scenario']} | {r['concurrency']} | {r['ok']} | {r['errors']} | "
            f"{r['throughput_rps']} | {lat.get('p50', '-')} | {lat.get('p95', '-')} | {lat.get('p99', '-')} |"
        )
    return "\n".join(lines)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8077")
    ap.add_argument("--golden", type=Path, default=Path("eval/golden/golden_v1.jsonl"))
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--search-requests", type=int, default=40)
    ap.add_argument("--ask-questions", type=int, default=12)
    ap.add_argument("--ask-concurrency", type=int, default=2)
    ap.add_argument(
        "--ask-skip", type=int, default=0, help="Skip this many from the end (fresh questions)."
    )
    ap.add_argument("--skip-ask", action="store_true", help="No new language-model calls.")
    ap.add_argument("--out", type=Path, default=Path("artifacts/load_test.json"))
    args = ap.parse_args()

    questions = golden_questions(args.golden)
    results = []
    async with httpx.AsyncClient(base_url=args.url, timeout=300) as client:  # warm-up, not measured
        await one_search(client, questions[0])
    # Different questions for each concurrency level, so the query-vector cache does not help search.
    offset = 0
    for c in args.concurrency:
        qs = questions[offset : offset + args.search_requests] or questions
        offset += args.search_requests
        results.append(await scenario(args.url, "search", qs, c, len(qs)))
        print(table(results[-1:]).splitlines()[-1], flush=True)
    end = len(questions) - args.ask_skip
    ask_qs = questions[end - args.ask_questions : end]
    if not args.skip_ask:
        results.append(await scenario(args.url, "ask", ask_qs, args.ask_concurrency, len(ask_qs)))
        print(table(results[-1:]).splitlines()[-1], flush=True)
    for c in args.concurrency:  # these are cached now (or were cached by an earlier run)
        results.append(await scenario(args.url, "ask-cached", ask_qs, c, max(40, len(ask_qs))))
        print(table(results[-1:]).splitlines()[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print(table(results))


if __name__ == "__main__":
    asyncio.run(main())
