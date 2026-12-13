# Results

Every measured number for this project. One row per experiment. Past rows are never edited; new runs add
new rows. Each row names the commit and the command that produced it.

## Retrieval and answer quality (own question set)

| ID | Date | Configuration | Split | Recall@10 | nDCG@10 | MRR@10 | Faithfulness | Answer correct | Abstain acc. | p95 latency | Commit | Command |
|----|------|---------------|-------|-----------|---------|--------|--------------|----------------|--------------|-------------|--------|---------|

## Public benchmarks (retriever only, nDCG@10)

| ID | Date | Retriever | NFCorpus | SciFact | TREC-COVID | Commit | Command |
|----|------|-----------|----------|---------|------------|--------|---------|

## PubMedQA (answer accuracy)

| ID | Date | Configuration | Accuracy | Macro-F1 | Commit | Command |
|----|------|---------------|----------|----------|--------|---------|

## Ablation summary

What each component added over the baseline.

## Local language model speed (Apple M3, 8 GB RAM)

One retrieval-style prompt (two abstracts and a question, about 260 prompt tokens), temperature 0, three
runs per model, each model loaded alone. "Warm" is the median of runs 2 and 3; "cold" is run 1 and
includes loading the model. Memory is the size Ollama reports for the loaded model. The machine was also
running other apps, so expect some noise.

| ID | Date | Model | Mode | Memory (GB) | Cold (s) | Warm (s) | Generation (tokens/s) | Tokens generated | Commit | Command |
|----|------|-------|------|-------------|----------|----------|-----------------------|------------------|--------|---------|
| L1 | 2026-12-13 | qwen3:4b-instruct | no thinking | 2.90 | 12.42 | 4.55 | 27.95 | 121 | dd9d1f0 | `uv run python scripts/bench_local_llm.py qwen3:4b-instruct qwen3:4b qwen3:4b+think llama3.2:3b` |
| L2 | 2026-12-13 | qwen3:4b | `think: false` requested (ignored: it still reasoned) | 2.90 | 32.70 | 35.70 | 22.35 | 796 | dd9d1f0 | same |
| L3 | 2026-12-13 | qwen3:4b | thinking on | 2.90 | 38.13 | 49.35 | 16.20 | 796 | dd9d1f0 | same |
| L4 | 2026-12-13 | llama3.2:3b | no thinking | 2.34 | 27.67 | 9.71 | 17.10 | 157 | dd9d1f0 | same |

## Corpus build (Apple M3, 8 GB RAM)

Wall time and peak resident memory from `/usr/bin/time -l`. The PubMed files were already on disk, so
download time is not included (each 75 MB file took 8.5–9.0 s to download here).

| ID | Date | Run | Documents | Wall time (s) | Peak memory (MB) | Commit | Command |
|----|------|-----|-----------|---------------|------------------|--------|---------|
| C1 | 2026-12-13 | 20k limit, forced rebuild | 20,000 | 18.46 | 303 | 4805eab | `/usr/bin/time -l .venv/bin/medrag ingest --limit 20000 --out data/corpus-20k --force` |
| C2 | 2026-12-13 | full, forced rebuild | 264,503 | 198.29 | 524 | 4805eab | `/usr/bin/time -l .venv/bin/medrag ingest --force` |
| C3 | 2026-12-13 | full, re-run with nothing to do | 264,503 | 0.63 | 83 | cf19639 | `/usr/bin/time -l .venv/bin/medrag ingest` |
| C4 | 2026-12-13 | 20k limit, into an empty folder | 20,000 | 23.36 | 282 | cf19639 | `/usr/bin/time -l .venv/bin/medrag ingest --limit 20000 --out data/corpus-20k` |
