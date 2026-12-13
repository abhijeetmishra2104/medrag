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

## Chunking (264,503 documents)

Token counts use the `BAAI/bge-base-en-v1.5` tokenizer without its two special tokens; the window is 510.
Rows K3 and K4 are estimated from counts, not built chunk by chunk.

| ID | Date | Strategy | Chunks | Per document | Median / p95 tokens | Tokens to embed | Text lost to truncation | Commit | Command |
|----|------|----------|--------|--------------|---------------------|-----------------|-------------------------|--------|---------|
| K1 | 2026-12-13 | whole document, cut at 510 tokens | 264,503 | 1.00 | 366 / 510 | 95,896,820 | 3,232,489 tokens (3.3%) | 84fc23a | `uv run python scripts/chunk_stats.py data/corpus` |
| K2 | 2026-12-13 | whole if it fits, else equal sentence windows, 1 sentence overlap (used) | 299,573 | 1.13 | 341 / 479 | 102,283,073 | none | 84fc23a | same |
| K3 | 2026-12-13 | fixed 256-token windows, 32 overlap | 507,386 | 1.92 | 280 / 297 | 139,459,696 | none | 84fc23a | same |
| K4 | 2026-12-13 | 3-sentence windows, step 2 | 1,269,543 | 4.80 | 126 / 177 | 164,064,405 | none | 84fc23a | same |
| K5 | 2026-12-13 | `medrag chunk` build (K2): 33,739 documents split, 2 chunks over the window | 299,573 | | | | | 6b33db7 | `/usr/bin/time -l .venv/bin/medrag chunk` (54.3 s wall, 638 MB peak) |

## Embedding speed

Passage embedding with `BAAI/bge-base-en-v1.5`, batch size as shown, texts sorted by length.
Rows E3–E7 ran on the M3 while it was swapping heavily (12.7 GB of swap in use by other apps); runs vary up
to 2x. Load time includes the first download of a model. Model quality is not measured here.

| ID | Date | Model | Hardware | Chunks | Chunks/s | Other | Commit | Command |
|----|------|-------|----------|--------|----------|-------|--------|---------|
| E1 | 2026-12-13 | bge-base-en-v1.5 | Kaggle Tesla T4, fp16, batch 128 | 299,573 | 123.8 | 2,420 s total; 12 shards at 121.8–124.1 chunks/s; torch 2.11, sentence-transformers 5.7 | 5ff3ae0 | `uv run python scripts/kaggle_embed.py run <user>` (notebooks/embed_corpus.ipynb) |
| E2 | 2026-12-13 | bge-base-en-v1.5 | M3, MPS, fp32, batch 32 | 2,000 | 11.2 | 178.7 s; 379 MB peak process memory | 84fc23a | `/usr/bin/time -l .venv/bin/python -m medrag.index.embed --chunks data/chunks --out data/vectors-sample/bge-base-en-v1.5 --limit 2000` |
| E3 | 2026-12-13 | bge-small-en-v1.5 (384-d) | M3, MPS, batch 32 | 256 | 58.6 (run 1), 32.7 (run 2) | one query: 10.9 / 27.9 ms median | 5b271c9 | `uv run python scripts/bench_embedders.py --n 256` |
| E4 | 2026-12-13 | bge-base-en-v1.5 (768-d) | M3, MPS, batch 32 | 256 | 12.3 (run 1), 6.1 (run 2) | one query: 18.5 / 28.5 ms median | 5b271c9 | same |
| E5 | 2026-12-13 | MedCPT Query + Article encoders (768-d) | M3, MPS, batch 32 | 256 | 13.5 (run 1), 11.7 (run 2) | one query: 16.7 / 22.0 ms median | 5b271c9 | same |
| E6 | 2026-12-13 | nomic-embed-text-v1.5 | M3, MPS | — | failed | its remote model code calls a method removed in transformers 5.27 | 5b271c9 | same (`uv run --with einops ...`) |
| E7 | 2026-12-13 | Kaggle fp16 vs laptop fp32 vectors, same 2,000 chunks | — | 2,000 | | cosine min 1.00000; same top 10 in 86.0% of 200 queries, top-10 overlap 0.996 | 5ff3ae0 | `uv run python scripts/compare_vectors.py data/vectors/bge-base-en-v1.5 data/vectors-sample/bge-base-en-v1.5` |

## Dense index (Qdrant 1.20.3 in Docker, 299,573 vectors × 768)

ANN recall@10 = share of the exact top 10 (numpy brute force over all vectors, 500 random paper titles as
queries, seed 13) that the index also returns. Qdrant's own exact search scores 0.996 against the numpy
answer (ties and float rounding at rank 10), so about 0.996 is the ceiling. Latency: one query at a time over
gRPC, vector search only, no payload, 500 queries, on the M3 under memory pressure. RAM: `docker stats` of
the Qdrant container after the sweep, only that collection loaded. Build = upload + graph build.
Float32 vectors are on disk in every row; quantised vectors are pinned in RAM.

| ID | Date | Index | Search | Recall@10 at ef 16 / 32 / 64 / 128 / 256 | p50 / p95 ms at ef 128 | Build (s) | RAM | Disk (MB) | Commit | Command |
|----|------|-------|--------|-------------------------------------------|------------------------|-----------|-----|-----------|--------|---------|
| I1 | 2026-12-13 | m 16, ef_construct 100, int8 | rescore, oversampling 2 (used) | 0.961 / 0.975 / 0.989 / 0.994 / 0.996 | 1.82 / 4.70 | 65.9 + 37.6 | 441 MiB | 1,703 | 34fa7cf | `bash scripts/bench_index_configs.sh` |
| I2 | 2026-12-13 | m 16, ef_construct 100, int8 | no rescore | 0.932 / 0.954 / 0.966 / 0.969 / 0.971 | 1.29 / 1.95 | same as I1 | | | 34fa7cf | same |
| I3 | 2026-12-13 | m 16, ef_construct 100, no quantisation | float32 from disk | 0.944 / 0.973 / 0.988 / 0.993 / 0.995 | 4.26 / 6.27 | 56.4 + 78.1 | 194 MiB (float32 pages live in the file cache, not counted) | 1,525 | 34fa7cf | same |
| I4 | 2026-12-13 | m 16, ef_construct 100, binary | rescore, oversampling 1 | 0.722 / 0.739 / 0.748 / 0.747 / 0.749 | 1.31 / 3.13 | 56.1 + 25.3 | 236 MiB | 1,490 | 34fa7cf | same |
| I5 | 2026-12-13 | m 16, ef_construct 100, binary | rescore, oversampling 2 | 0.831 / 0.847 / 0.857 / 0.860 / 0.861 | 1.10 / 1.62 | same as I4 | | | 34fa7cf | same |
| I6 | 2026-12-13 | m 16, ef_construct 100, binary | rescore, oversampling 4 | 0.916 / 0.916 / 0.923 / 0.927 / 0.928 | 2.12 / 4.57 | same as I4 | | | 34fa7cf | same |
| I7 | 2026-12-13 | m 16, ef_construct 100, binary | no rescore | 0.531 / 0.540 / 0.542 / 0.543 / 0.544 | 1.07 / 1.47 | same as I4 | | | 34fa7cf | same |
| I8 | 2026-12-13 | m 32, ef_construct 200, int8 | rescore, oversampling 2 | 0.975 / 0.986 / 0.994 / 0.996 / 0.996 | 1.65 / 2.49 | 53.8 + 57.5 | 473 MiB | 1,777 | 34fa7cf | same |
| I9 | 2026-12-13 | m 8, ef_construct 64, int8 | rescore, oversampling 2 | 0.915 / 0.945 / 0.971 / 0.984 / 0.992 | 1.41 / 3.02 | 52.2 + 27.2 | 466 MiB | 1,827 | 34fa7cf | same |
| I10 | 2026-12-13 | I1 settings, the configured collection | rescore, ef 128, with payload | 0.993 | 4.88 / 6.52 (with payload) | 60.4 + 33.3 | 419 MB process + 238 MB file cache (cgroup `memory.stat` after 500 queries) | 1,677 | 34fa7cf | `uv run medrag index` then `uv run python scripts/bench_index.py sweep --collection medrag_chunks --label final --ef 64,128 --modes rescore` |

## Query latency, end to end (embed the query + search with payload, k = 10)

| ID | Date | Query encoder device | Encode p50 / p95 (ms) | Encode + search p50 / p95 (ms) | Queries | Commit | Command |
|----|------|----------------------|-----------------------|--------------------------------|---------|--------|---------|
| Q1 | 2026-12-13 | M3 CPU (used) | 19.4 / 22.7 | 24.6 / 28.8 | 200 | 34fa7cf | `uv run python scripts/bench_index.py e2e --device cpu` |
| Q2 | 2026-12-13 | M3 MPS | 20.9 / 31.5 | 27.8 / 38.8 | 200 | 34fa7cf | `uv run python scripts/bench_index.py e2e --device mps` |
