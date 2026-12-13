"""Speed and memory of candidate embedding models on this machine (each model in a fresh process).

For each model: load time, resident memory after loading, passages per second on real chunks, and the
median time to embed one short query. Quality is not measured here (that needs labelled questions).

Load time includes the download the first time a model is used. Peak memory is the whole process
(Python, torch and the model).

Usage: uv run python scripts/bench_embedders.py [--n 256] [--device mps] [models...]
Models: bge-small, bge-base, medcpt, nomic
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time

import pyarrow.parquet as pq

MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "medcpt": "ncbi/MedCPT-Article-Encoder",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
}
QUERIES = [
    "Does metformin lower cancer risk in type 2 diabetes?",
    "long-term outcomes of TAVR versus surgical aortic valve replacement",
    "gut microbiome changes after antibiotic treatment in infants",
    "efficacy of GLP-1 receptor agonists for weight loss",
    "risk factors for postoperative delirium in elderly patients",
]


def run_one(key: str, n: int, device: str) -> dict[str, object]:
    import numpy as np
    import torch

    table = pq.read_table("data/chunks/part-00000.parquet", columns=["title", "text"]).slice(0, n)
    titles, texts = table["title"].to_pylist(), table["text"].to_pylist()

    t0 = time.perf_counter()
    if key == "medcpt":
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
        art = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").to(device).eval()
        qtok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        qry = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()

        @torch.no_grad()
        def enc_passages(ts: list[str], xs: list[str]) -> np.ndarray:
            out = []
            order = sorted(range(len(ts)), key=lambda i: len(ts[i]) + len(xs[i]))
            for s in range(0, len(order), 32):
                idx = order[s : s + 32]
                b = tok(
                    [[ts[i], xs[i]] for i in idx],
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=512,
                ).to(device)
                out.append(art(**b).last_hidden_state[:, 0, :].float().cpu().numpy())
            return np.concatenate(out)

        @torch.no_grad()
        def enc_query(q: str) -> np.ndarray:
            b = qtok([q], truncation=True, padding=True, return_tensors="pt", max_length=64).to(
                device
            )
            return qry(**b).last_hidden_state[:, 0, :].float().cpu().numpy()

        dim = 768
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODELS[key], device=device, trust_remote_code=key == "nomic")
        model.max_seq_length = 512
        p_prefix, q_prefix = (
            ("search_document: ", "search_query: ")
            if key == "nomic"
            else ("", "Represent this sentence for searching relevant passages: ")
        )

        def enc_passages(ts: list[str], xs: list[str]) -> np.ndarray:
            docs = [f"{p_prefix}{t} {x}" for t, x in zip(ts, xs, strict=True)]
            return model.encode(docs, batch_size=32, normalize_embeddings=True)

        def enc_query(q: str) -> np.ndarray:
            return model.encode([q_prefix + q], normalize_embeddings=True)

        dim = model.get_embedding_dimension()
    load_s = time.perf_counter() - t0
    if device == "mps":
        torch.mps.synchronize()

    enc_passages(titles[:16], texts[:16])  # warm-up
    t0 = time.perf_counter()
    vecs = enc_passages(titles, texts)
    passage_s = time.perf_counter() - t0
    for q in QUERIES:
        enc_query(q)  # warm-up
    times = []
    for _ in range(4):
        for q in QUERIES:
            t0 = time.perf_counter()
            enc_query(q)
            times.append(time.perf_counter() - t0)
    return {
        "model": MODELS[key] if key != "medcpt" else "ncbi/MedCPT (Query + Article encoders)",
        "dim": int(dim),
        "load_s": round(load_s, 1),
        "peak_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1e6 if sys.platform == "darwin" else 1e3)
        ),
        "passages_per_s": round(len(vecs) / passage_s, 1),
        "query_ms_median": round(statistics.median(times) * 1000, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(run_one(args.child, args.n, args.device)))
        return
    rows = []
    for key in args.models:
        out = subprocess.run(
            [sys.executable, __file__, "--child", key, "--n", str(args.n), "--device", args.device],
            capture_output=True,
            text=True,
        )
        if out.returncode:
            print(f"{key} failed:\n{out.stderr[-2000:]}", file=sys.stderr)
            continue
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(rows[-1], file=sys.stderr)
    print(
        f"\n{args.n} chunks from data/chunks/part-00000.parquet, device {args.device}, batch 32\n"
    )
    print(
        "| model | dim | load (s) | peak process memory (MB) | passages/s | one query (ms, median) |"
    )
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['model']} | {r['dim']} | {r['load_s']} | {r['peak_mb']} | "
            f"{r['passages_per_s']} | {r['query_ms_median']} |"
        )


if __name__ == "__main__":
    main()
