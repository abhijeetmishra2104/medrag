# Results

Every measured number for this project. One row per experiment. Past rows are never edited; new runs add
new rows. Each row names the commit and the command that produced it.

## Retrieval and answer quality (own question set)

Golden set `eval/golden/golden_v1.jsonl`, relevance labels `eval/golden/qrels_v1.jsonl`. Values are means
with 95% bootstrap intervals. Retrieval metrics are over answerable questions, at the paper level, from 50
retrieved chunks. Context recall: share of relevant papers that reached the model's passages. Faithfulness
and citation precision / recall: over answers given, judged sentence by sentence. Answer correct: over
answerable questions (an abstention scores 0; partial = 0.5). Abstain acc.: answered when answerable,
abstained when not. Refusal acc.: personal-advice questions refused. Latency: full answer, live calls
only, without our own rate-limiter wait. The run folder holds the per-question results and the report.

Relevance labels grow when a new search method is added: every paper a new method puts in a top 10 without a
label is judged first, with the same judge and prompt, so a method is not marked wrong for finding papers no
earlier method found. Rows are only comparable when scored with the same labels. R1 used the labels as built
for dense search (3,443); R2 onward use the labels after keyword and hybrid search were added (6,203), which
is why dense retrieval scores lower in R2 than in R1: more relevant papers are known. "Retrieval only" rows
have no answers, so the answer columns are n/a.

| ID | Date | Configuration | Split (n) | Recall@10 | nDCG@10 | MRR@10 | Context recall | Faithfulness | Citation P / R | Answer correct | Abstain acc. | Refusal acc. | p95 answer latency (s) | Run | Commit | Command |
|----|------|---------------|-----------|-----------|---------|--------|----------------|--------------|----------------|----------------|--------------|--------------|------------------------|-----|--------|---------|
| R1 | 2026-12-22 | baseline_dense | test (142) | 0.910 [0.877, 0.941] | 0.920 [0.896, 0.944] | 0.983 [0.961, 1.000] | 0.787 [0.736, 0.836] | 0.988 [0.975, 0.997] | 1.000 / 0.885 | 0.884 [0.838, 0.926] | 0.985 [0.963, 1.000] | 0.875 [0.625, 1.000] | n/a | artifacts/eval/runs/20261222-085601_baseline_dense_test | 8237a25 | `uv run medrag eval --config baseline_dense` |
| R2 | 2026-12-22 | baseline_dense (retrieval only) | test (142) | 0.822 [0.775, 0.867] | 0.888 [0.859, 0.917] | 0.985 [0.965, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261222-105705_baseline_dense_test | 98322af | `uv run medrag eval --config baseline_dense --no-generate` |
| R3 | 2026-12-22 | bm25 (retrieval only) | test (142) | 0.742 [0.686, 0.797] | 0.828 [0.790, 0.864] | 0.963 [0.933, 0.987] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261222-105714_bm25_test | 98322af | `uv run medrag eval --config bm25 --no-generate` |
| R4 | 2026-12-22 | hybrid_rrf (retrieval only) | test (142) | 0.807 [0.760, 0.854] | 0.885 [0.858, 0.910] | 1.000 [1.000, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261222-105722_hybrid_rrf_test | 98322af | `uv run medrag eval --config hybrid_rrf --no-generate` |
| R5 | 2026-12-22 | hybrid_weighted (retrieval only) | test (142) | 0.823 [0.778, 0.867] | 0.894 [0.868, 0.918] | 0.995 [0.986, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261222-105736_hybrid_weighted_test | 98322af | `uv run medrag eval --config hybrid_weighted --no-generate` |
| R6 | 2026-12-22 | baseline_dense | test (142) | 0.796 [0.747, 0.844] | 0.878 [0.847, 0.907] | 0.985 [0.965, 1.000] | 0.677 [0.616, 0.732] | 0.988 [0.975, 0.997] | 1.000 / 0.885 | 0.884 [0.838, 0.926] | 0.985 [0.963, 1.000] | 0.875 [0.625, 1.000] | n/a | artifacts/eval/runs/20261222-180915_baseline_dense_test | 2f55601 | `uv run medrag eval --config baseline_dense` |
| R7 | 2026-12-22 | hybrid_weighted | test (142) | 0.797 [0.750, 0.845] | 0.883 [0.856, 0.909] | 0.995 [0.986, 1.000] | 0.702 [0.647, 0.756] | 0.995 [0.985, 1.000] | 1.000 / 0.875 | 0.889 [0.847, 0.926] | 0.993 [0.978, 1.000] | 1.000 [1.000, 1.000] | 0.9 (n=20) | artifacts/eval/runs/20261222-181923_hybrid_weighted_test | 6bbc21a | `uv run medrag eval --config hybrid_weighted` |
| R8 | 2026-12-23 | hybrid_medcpt | test (142) | 0.824 [0.780, 0.866] | 0.892 [0.868, 0.917] | 0.995 [0.986, 1.000] | 0.727 [0.672, 0.779] | 0.989 [0.976, 0.997] | 0.998 / 0.880 | 0.875 [0.824, 0.921] | 0.985 [0.963, 1.000] | 1.000 [1.000, 1.000] | 1.2 (n=130) | artifacts/eval/runs/20261222-182032_hybrid_medcpt_test | 9813fe4 | `uv run medrag eval --config hybrid_medcpt` |
| R9 | 2026-12-23 | hybrid_medcpt_k10 | test (142) | 0.824 [0.780, 0.866] | 0.892 [0.868, 0.917] | 0.995 [0.986, 1.000] | 0.801 [0.755, 0.845] | 0.986 [0.972, 0.997] | 1.000 / 0.874 | 0.894 [0.852, 0.935] | 0.985 [0.963, 1.000] | 1.000 [1.000, 1.000] | 1.5 (n=134) | artifacts/eval/runs/20261222-183135_hybrid_medcpt_k10_test | 879fa71 | `uv run medrag eval --config hybrid_medcpt_k10` |
| R10 | 2026-12-23 | baseline_dense (retrieval only, labels after pooling the fine-tuned embedder: 8,672) | test (142) | 0.769 [0.720, 0.820] | 0.866 [0.834, 0.896] | 0.985 [0.965, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261223-120436_baseline_dense_test | 4d542dd | `uv run medrag eval --config baseline_dense --split test --no-generate --no-judge --no-record` |
| R11 | 2026-12-23 | hybrid_medcpt (retrieval only, 8,672 labels) | test (142) | 0.795 [0.750, 0.839] | 0.880 [0.854, 0.904] | 0.995 [0.986, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261223-120454_hybrid_medcpt_test | 4d542dd | `uv run medrag eval --config hybrid_medcpt --split test --no-generate --no-judge --no-record` |
| R12 | 2026-12-23 | baseline_dense with the fine-tuned embedder hn5-n20k-t02-golden (retrieval only, 8,672 labels) | test (142) | 0.781 [0.732, 0.828] | 0.871 [0.845, 0.897] | 0.995 [0.986, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261223-120512_baseline_dense_ft-hn5-n20k-t02-golden_test | 4d542dd | `uv run python scripts/eval_ft_embedder.py --run hn5-n20k-t02-golden --config baseline_dense --split test` |
| R13 | 2026-12-23 | hybrid_medcpt with the fine-tuned embedder hn5-n20k-t02-golden (retrieval only, 8,672 labels) | test (142) | 0.819 [0.775, 0.863] | 0.887 [0.862, 0.912] | 0.995 [0.986, 1.000] | n/a | n/a | n/a | n/a | n/a | n/a | n/a | artifacts/eval/runs/20261223-120614_hybrid_medcpt_ft-hn5-n20k-t02-golden_test | 4d542dd | `uv run python scripts/eval_ft_embedder.py --run hn5-n20k-t02-golden --config hybrid_medcpt --split test` |

## Search latency (retriever only)

Wall-clock time per query on the development laptop (Apple M3, 8 GB), including query encoding (dense) and
fetching chunk text from Qdrant, top 10 chunks. All 236 golden questions, three rounds after one warm-up
round (708 queries per retriever). Hybrid runs both searches in parallel threads, weighted fusion, 100
candidates from each. `uv run python scripts/retrieval_latency.py --rounds 3`, commit 21db508.

| Retriever | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|
| dense (bge-base, Qdrant) | 29.2 | 45.3 | 96.1 |
| BM25 (bio_nostem, memory-mapped) | 7.8 | 29.4 | 88.8 |
| hybrid (weighted 0.6, depth 100/100) | 49.8 | 109.4 | 315.4 |

## Public benchmarks (retriever only)

BEIR test splits, exact (brute-force) search over the whole benchmark corpus, title + text embedded as one
passage, graded nDCG@10 as `trec_eval` computes it. Published numbers for the same model are only a sanity
check: small differences come from text joining, truncation and tie handling.

| ID | Date | Retriever | Dataset | Queries | Documents | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Commit | Command |
|----|------|-----------|---------|---------|-----------|---------|-----------|------------|--------|--------|---------|
| B1 | 2026-12-17 | BAAI/bge-base-en-v1.5 (dense, exact) | nfcorpus | 323 | 3,633 | 0.374 | 0.178 | 0.337 | 0.564 | 1716781-dirty | `uv run medrag eval beir nfcorpus scifact --device mps` |
| B2 | 2026-12-17 | BAAI/bge-base-en-v1.5 (dense, exact) | scifact | 300 | 5,183 | 0.740 | 0.874 | 0.967 | 0.703 | 13b6bcd-dirty | `uv run medrag eval beir scifact --device mps` |
| B3 | 2026-12-17 | BAAI/bge-base-en-v1.5 (dense, exact) | trec-covid | 50 | 171,332 | 0.779 | 0.022 | 0.141 | 0.918 | 7ce9507 | `uv run medrag eval beir trec-covid --device mps` |
| B4 | 2026-12-22 | BM25 bio_nostem (k1 1.2, b 0.75) | nfcorpus | 323 | 3,633 | 0.308 | 0.146 | 0.234 | 0.515 | 5eecbb9-dirty | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever bm25` |
| B5 | 2026-12-22 | BM25 bio_nostem (k1 1.2, b 0.75) | scifact | 300 | 5,183 | 0.673 | 0.799 | 0.893 | 0.640 | 5eecbb9-dirty | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever bm25` |
| B6 | 2026-12-22 | BM25 bio_nostem (k1 1.2, b 0.75) | trec-covid | 50 | 171,332 | 0.599 | 0.016 | 0.114 | 0.815 | e095683-dirty | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever bm25` |
| B7 | 2026-12-22 | hybrid RRF c=60, depth 100/100 (bge-base + BM25 bio_nostem k1 1.2 b 0.75) | nfcorpus | 323 | 3,633 | 0.365 | 0.176 | 0.337 | 0.583 | 21db508 | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever rrf --retriever weighted` |
| B8 | 2026-12-22 | hybrid weighted alpha=0.6, depth 100/100 (bge-base + BM25 bio_nostem k1 1.2 b 0.75) | nfcorpus | 323 | 3,633 | 0.378 | 0.182 | 0.339 | 0.588 | 21db508 | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever rrf --retriever weighted` |
| B9 | 2026-12-22 | hybrid RRF c=60, depth 100/100 (bge-base + BM25 bio_nostem k1 1.2 b 0.75) | scifact | 300 | 5,183 | 0.728 | 0.849 | 0.969 | 0.698 | 21db508 | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever rrf --retriever weighted` |
| B10 | 2026-12-22 | hybrid weighted alpha=0.6, depth 100/100 (bge-base + BM25 bio_nostem k1 1.2 b 0.75) | scifact | 300 | 5,183 | 0.768 | 0.904 | 0.969 | 0.733 | 21db508 | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever rrf --retriever weighted` |
| B11 | 2026-12-22 | hybrid RRF c=60, depth 100/100 (bge-base + BM25 bio_nostem k1 1.2 b 0.75) | trec-covid | 50 | 171,332 | 0.777 | 0.021 | 0.141 | 0.960 | 21db508 | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever rrf --retriever weighted` |
| B12 | 2026-12-22 | hybrid weighted alpha=0.6, depth 100/100 (bge-base + BM25 bio_nostem k1 1.2 b 0.75) | trec-covid | 50 | 171,332 | 0.782 | 0.022 | 0.142 | 0.911 | 21db508 | `uv run medrag eval beir nfcorpus scifact trec-covid --retriever rrf --retriever weighted` |

BM25 and hybrid settings (tokenizer, k1, b, fusion method, alpha, depth) were chosen on the dev split of the
own question set and never tuned on BEIR. nDCG@10 with 95% bootstrap intervals over queries, and the paired
difference from dense (B1–B3) on the same queries (`uv run python scripts/beir_compare.py nfcorpus scifact
trec-covid`):

| Dataset | Dense | BM25 (vs dense) | Hybrid RRF (vs dense) | Hybrid weighted (vs dense) |
|---|---|---|---|---|
| nfcorpus | 0.374 [0.338, 0.410] | 0.308 [0.274, 0.343] (−0.065 [−0.087, −0.044], p 0.0001) | 0.365 [0.330, 0.400] (−0.009 [−0.023, +0.005], p 0.22) | 0.378 [0.343, 0.414] (+0.004 [−0.005, +0.013], p 0.38) |
| scifact | 0.740 [0.700, 0.780] | 0.673 [0.628, 0.717] (−0.067 [−0.104, −0.032], p 0.0003) | 0.728 [0.686, 0.770] (−0.013 [−0.039, +0.012], p 0.33) | 0.768 [0.729, 0.806] (+0.027 [+0.009, +0.046], p 0.003) |
| trec-covid | 0.779 [0.721, 0.832] | 0.599 [0.523, 0.674] (−0.180 [−0.240, −0.123], p 0.0001) | 0.777 [0.712, 0.838] (−0.003 [−0.044, +0.038], p 0.89) | 0.782 [0.722, 0.840] (+0.003 [−0.021, +0.026], p 0.82) |

## PubMedQA (answer accuracy)

Expert-labelled PubMedQA test split (500 questions; yes 276, no 169, maybe 55), reasoning-required setting:
the model sees the abstract without its conclusion and answers yes, no or maybe. This measures the
answering model's reading, not retrieval. Accuracy with a 95% bootstrap interval; an unreadable reply
counts as wrong.

| ID | Date | Model | Setting | Questions | Accuracy | Macro-F1 | Unreadable replies | Commit | Command |
|----|------|-------|---------|-----------|----------|----------|--------------------|--------|---------|
| P1 | 2026-12-20 | groq/openai/gpt-oss-120b | reasoning required, prompt pubmedqa_v1, temperature 0 | 100 of 500 (seed 0) | 0.630 [0.530, 0.720] | 0.598 | 0 | ebec6da | `uv run medrag eval pubmedqa` |

## Judge agreement with hand labels

The LLM judge's verdicts compared with labels given to the same answers without seeing the judge's
verdict. "Labels by" says who labelled: `owner` is a person; `model:<name>` is a second, different model
standing in for a person (a weaker check: it measures agreement between two models). Cells: exact
agreement / Cohen's kappa / linearly weighted kappa. Correctness classes: correct, partial, incorrect. Faithfulness classes: yes (every claim supported), partial, no.

| ID | Date | Judge | Labels by | Prompts | Run | Answers | Correctness | Faithfulness | Commit | Command |
|----|------|-------|-----------|---------|-----|---------|-------------|--------------|--------|---------|
| J1 | 2026-12-22 | nvidia/nvidia/nemotron-3-ultra-550b-a55b | model:fable-5.2 | judge_correctness_v1, judge_faithfulness_v1 | artifacts/eval/runs/20261222-085601_baseline_dense_test | 50 | 0.920 / 0.841 / 0.848 | 0.880 / 0.440 / 0.440 | 840bfa0 | `uv run medrag eval agreement --labeller model:fable-5.2` |

## Reranker choice (dev split)

Cross-encoders re-score the first N chunks of a first stage (100 candidates), dev split, 70 answerable
questions; every paper a setting put in a top 10 was labelled first (631 new labels). Scores computed once per
model on a Kaggle T4 (30,539 pairs per model: MiniLM 171 s, MedCPT 894 s, bge-reranker-base 963 s) and the
rankings built from them: `uv run python scripts/rerank_sweep.py table`. Laptop time is for N chunks of one
question (Apple M3 MPS, 20 questions, `scripts/rerank_sweep.py latency`).

| First stage | Reranker @N | nDCG@10 | recall@10 | recall@20 | laptop p50 / p95 (ms) |
|---|---|---|---|---|---|
| dense | none | 0.803 | 0.619 | 0.738 | |
| dense | MedCPT @30 | 0.842 | 0.678 | 0.773 | 2,016 / 2,194 |
| dense | MedCPT @50 | 0.842 | 0.690 | 0.784 | 3,451 / 3,789 |
| hybrid | none | 0.835 | 0.662 | 0.761 | |
| hybrid | MedCPT @10 | 0.837 | 0.662 | 0.761 | 661 / 759 |
| hybrid | MedCPT @20 | 0.842 | 0.684 | 0.761 | 1,278 / 1,418 |
| hybrid | MedCPT @30 | 0.846 | 0.698 | 0.791 | 2,016 / 2,194 |
| hybrid | MedCPT @50 | 0.844 | 0.699 | 0.794 | 3,451 / 3,789 |
| hybrid | MedCPT @100 | 0.838 | 0.695 | 0.787 | |
| hybrid | bge-reranker-base @30 | 0.813 | 0.652 | 0.771 | |
| hybrid | bge-reranker-base @50 | 0.796 | 0.634 | 0.751 | |
| hybrid | MiniLM-L6 @30 | 0.800 | 0.640 | 0.744 | 367 / 424 |
| hybrid | MiniLM-L6 @50 | 0.784 | 0.618 | 0.731 | 627 / 720 |

Paired against the same first stage without a reranker: dense + MedCPT @30 nDCG@10 +0.039 [+0.008, +0.077]
p 0.016; hybrid + MedCPT @30 recall@20 +0.029 [+0.005, +0.055] p 0.023 (nDCG@10 +0.011, p 0.28); hybrid +
bge @50 nDCG@10 −0.039 [−0.065, −0.014] p 0.004; hybrid + MiniLM @50 −0.051 [−0.076, −0.027] p < 0.001.
MedCPT @30 vs @50: −0.002, p 0.75. Chosen: MedCPT, N = 30.

## Study-type filters read from the question

Rules read a requested study type from the question (randomized trials, meta-analyses, systematic reviews)
and apply it either as a hard filter (only matching papers are searched) or as a soft boost (matching chunks
move up 5 places). Year filters were not tested: 96.6% of the corpus is from 2025. Hybrid first stage, no
reranker; every top-10 paper labelled (454 new labels). `uv run python scripts/filter_eval.py report`.
Type match@10 = share of the top 10 papers that have a requested type.

| Questions | Mode | nDCG@10 | type match@10 | nDCG@10 vs off (paired) | source paper missing from top 10 |
|---|---|---|---|---|---|
| 24 handwritten study-type questions | off | 0.766 | 0.233 | | |
| | hard | 0.414 | 1.000 | −0.352 [−0.493, −0.220] p < 0.001 | |
| | soft | 0.745 | 0.287 | −0.021 [−0.080, +0.028] p 0.50 | |
| 6 golden questions where the rules fire | off | 0.891 | 0.233 | | 0 of 6 |
| | hard | 0.607 | 1.000 | −0.284 [−0.603, −0.040] p 0.13 | 2 of 6 |
| | soft | 0.833 | 0.300 | −0.058 [−0.186, +0.015] p 0.75 | 0 of 6 |

The rules extract the intended type for all 24 handwritten questions. Filters stay off by default.

## Ablation summary

What each component added over the baseline.

### retrieval_v1 (test split, 142 questions)

Retrieval only. Each row adds one component to the row above. Model, depth, fusion weight and query settings were chosen on the dev split; this table is the one-time test confirmation. Rows marked "not kept" are shown so the table includes what did not help.

Command: `uv run medrag eval ablation --grid retrieval_v1 --split test --reuse --no-latency --record` · commit `94d5e1c` · 2026-12-22

| Step | ndcg@10 | recall@10 | recall@20 | Δ ndcg@10 vs previous | Δ ndcg@10 vs first | Δ recall@20 vs previous | Δ recall@20 vs first | judged@10 |
|---|---|---|---|---|---|---|---|---|
| baseline: dense (bge-base) | 0.878 [0.847, 0.907] | 0.796 [0.747, 0.844] | 0.860 [0.823, 0.896] | — | — | — | — | 1.000 |
| + hybrid (BM25, weighted 0.6) | 0.883 [0.856, 0.909] | 0.797 [0.750, 0.845] | 0.886 [0.853, 0.918] | +0.005 [-0.006, +0.016] p 0.410 | same | +0.026* [+0.007, +0.047] p 0.010 | same | 1.000 |
| + MedCPT rerank @30 | 0.892 [0.868, 0.917] | 0.824 [0.780, 0.866] | 0.904 [0.873, 0.932] | +0.010 [-0.004, +0.023] p 0.162 | +0.014 [-0.004, +0.034] p 0.137 | +0.017 [+0.001, +0.036] p 0.051 | +0.043* [+0.021, +0.068] p 0.000 | 1.000 |
| + multi-query rewriting (not kept) | 0.895 [0.870, 0.918] | 0.828 [0.783, 0.870] | 0.903 [0.870, 0.934] | +0.002 [-0.003, +0.008] p 0.497 | +0.017 [-0.002, +0.035] p 0.079 | -0.001 [-0.013, +0.010] p 0.867 | +0.042* [+0.018, +0.068] p 0.001 | 1.000 |
| + soft study-type filter (not kept) | 0.894 [0.870, 0.918] | 0.828 [0.783, 0.870] | 0.903 [0.870, 0.934] | -0.000 [-0.000, +0.000] p 1.000 | +0.016 [-0.002, +0.035] p 0.080 | +0.000 [+0.000, +0.000] p 1.000 | +0.042* [+0.018, +0.068] p 0.001 | 1.000 |

Notes. 108 answerable test questions carry the retrieval metrics; every paper any row put in a top 10 was
labelled first (judged@10 = 1.000). Reranker scores for the MedCPT rows were computed on a Kaggle T4 and
looked up by these runs (`retrieval.rerank.score_cache`; 0 of 4,260 pairs missing for the MedCPT row, 147
scored live for the multi-query rows); the same model scored on the laptop gave identical rankings (largest
score difference 6.9e-6 for MiniLM across 30,539 pairs). Multi-query reads LLM rewrites from the cache.
Because of those caches, the time column is left out here; measured times per stage are in the next table.
The soft filter changes nothing on this split: the study-type rules fire on only a few test questions
(effect on 24 study-type questions: `scripts/filter_eval.py report`).

### Time per stage (Apple M3, 8 GB, measured separately)

| Stage | p50 (ms) | p95 (ms) | Measured by |
|---|---|---|---|
| Hybrid first stage (dense + BM25, top 10) | 49.8 | 109.4 | Search latency table above (708 queries) |
| MedCPT rerank, 10 chunks | 661 | 759 | `scripts/rerank_sweep.py latency`, 20 questions, MPS, 37% memory free |
| MedCPT rerank, 30 chunks | 2,016 | 2,194 | same run, 24% memory free |
| MedCPT rerank, 50 chunks | 3,451 | 3,789 | same run, 20% memory free |
| MiniLM rerank, 30 chunks (for scale) | 367 | 424 | same run |
| LLM query rewrite, one call (qwen4-35b-a3b, NVIDIA free tier) | 57,500 / 114,600 | | two single calls (multi / rewrite), 2026-12-22 |
| Answer generation (gpt-oss-120b on Groq, 6 passages) | 1,061 | 2,304 | answered hybrid test run, 70 live answers, limiter wait excluded |

With MedCPT at 30 chunks on this laptop, the reranker is the slowest local step (about 65 ms per chunk);
query rewriting through a free hosted model is slower by a factor of about 30 and is not used.

### query_dev (dev split, 94 questions)

Query transformations, each alone on top of the hybrid first stage (no reranker), retrieval only. Read the "vs first" column: every row is one change from the hybrid row.

Command: `uv run medrag eval ablation --grid query_dev --split dev --reuse --no-latency --record` · commit `1f08a7e` · 2026-12-22

| Step | ndcg@10 | recall@10 | recall@20 | Δ ndcg@10 vs previous | Δ ndcg@10 vs first | Δ recall@20 vs previous | Δ recall@20 vs first | judged@10 |
|---|---|---|---|---|---|---|---|---|
| hybrid (weighted 0.6) | 0.835 [0.801, 0.869] | 0.662 [0.594, 0.734] | 0.761 [0.704, 0.820] | — | — | — | — | 1.000 |
| + abbreviation expansion | 0.834 [0.800, 0.868] | 0.670 [0.601, 0.741] | 0.754 [0.695, 0.812] | -0.001 [-0.012, +0.009] p 0.832 | same | -0.008 [-0.027, +0.008] p 0.483 | same | 1.000 |
| + LLM rewrite | 0.804 [0.756, 0.850] | 0.652 [0.578, 0.726] | 0.767 [0.710, 0.824] | -0.029 [-0.077, +0.012] p 0.221 | -0.030 [-0.078, +0.011] p 0.199 | +0.014 [-0.022, +0.052] p 0.495 | +0.006 [-0.029, +0.044] p 0.761 | 1.000 |
| + HyDE | 0.801 [0.755, 0.846] | 0.639 [0.564, 0.716] | 0.723 [0.658, 0.788] | -0.003 [-0.035, +0.033] p 0.872 | -0.033 [-0.074, +0.002] p 0.077 | -0.044* [-0.090, -0.004] p 0.045 | -0.038 [-0.091, +0.012] p 0.145 | 0.999 |
| + multi-query (RRF) | 0.840 [0.803, 0.874] | 0.672 [0.600, 0.743] | 0.803 [0.752, 0.853] | +0.039* [+0.012, +0.066] p 0.007 | +0.005 [-0.024, +0.031] p 0.733 | +0.080* [+0.041, +0.125] p 0.000 | +0.042* [+0.009, +0.079] p 0.021 | 1.000 |

### evidence_dev (dev split, 94 questions)

Evidence-aware ordering on top of the hybrid first stage (no reranker), retrieval only: chunks of systematic reviews, meta-analyses and randomized trials move up N places. Every row is one change from the hybrid row.

Command: `uv run medrag eval ablation --grid evidence_dev --split dev --reuse --no-latency --record` · commit `1f08a7e` · 2026-12-22

| Step | ndcg@10 | recall@10 | recall@20 | Δ ndcg@10 vs previous | Δ ndcg@10 vs first | Δ recall@20 vs previous | Δ recall@20 vs first | judged@10 |
|---|---|---|---|---|---|---|---|---|
| hybrid (weighted 0.6) | 0.835 [0.801, 0.869] | 0.662 [0.594, 0.734] | 0.761 [0.704, 0.820] | — | — | — | — | 1.000 |
| + evidence ordering, 3 places | 0.806 [0.770, 0.841] | 0.662 [0.593, 0.734] | 0.761 [0.704, 0.820] | -0.029* [-0.054, -0.007] p 0.009 | same | +0.000 [+0.000, +0.000] p 1.000 | same | 1.000 |
| + evidence ordering, 5 places | 0.785 [0.746, 0.823] | 0.658 [0.588, 0.730] | 0.762 [0.704, 0.820] | -0.021* [-0.037, -0.007] p 0.001 | -0.050* [-0.078, -0.024] p 0.000 | +0.000 [+0.000, +0.001] p 1.000 | +0.000 [+0.000, +0.001] p 1.000 | 1.000 |

### final_v1 (test split, 142 questions)

The whole system on the held-out test split, retrieval only. Kept components build on each other (dense, then hybrid, then MedCPT reranking). Each "not kept" row is one change to the MedCPT row and its "vs previous" column compares it with that row. Every setting was chosen on the dev split; this is the single test look.

Command: `uv run medrag eval ablation --grid final_v1 --split test --reuse --no-latency --record` · commit `620ecfe` · 2026-12-23

| Step | ndcg@10 | recall@10 | recall@20 | Δ ndcg@10 vs previous | Δ ndcg@10 vs first | Δ recall@20 vs previous | Δ recall@20 vs first | judged@10 |
|---|---|---|---|---|---|---|---|---|
| baseline: dense (bge-base) | 0.866 [0.834, 0.896] | 0.768 [0.717, 0.818] | 0.836 [0.798, 0.875] | — | — | — | — | 1.000 |
| + hybrid (BM25, weighted 0.6) | 0.870 [0.843, 0.897] | 0.769 [0.719, 0.819] | 0.862 [0.826, 0.897] | +0.005 [-0.007, +0.016] p 0.423 | same | +0.025* [+0.008, +0.044] p 0.006 | same | 1.000 |
| + MedCPT rerank @30 (production) | 0.880 [0.854, 0.904] | 0.794 [0.748, 0.838] | 0.880 [0.847, 0.912] | +0.009 [-0.004, +0.022] p 0.171 | +0.014 [-0.005, +0.033] p 0.145 | +0.018* [+0.001, +0.037] p 0.044 | +0.043* [+0.022, +0.066] p 0.000 | 1.000 |
| + multi-query rewriting (not kept) | 0.882 [0.857, 0.906] | 0.798 [0.751, 0.842] | 0.876 [0.840, 0.911] | +0.002 [-0.003, +0.008] p 0.505 | +0.016 [-0.002, +0.034] p 0.087 | -0.004 [-0.018, +0.010] p 0.606 | +0.040* [+0.013, +0.068] p 0.003 | 1.000 |
| fine-tuned embedder instead of bge-base (not kept) | 0.887 [0.862, 0.912] | 0.818 [0.773, 0.862] | 0.891 [0.858, 0.922] | +0.007 [-0.002, +0.018] p 0.143 | +0.021* [+0.001, +0.042] p 0.046 | +0.011 [-0.017, +0.041] p 0.464 | +0.054* [+0.021, +0.088] p 0.002 | 1.000 |
| fine-tuned MiniLM-L12 instead of MedCPT (not kept) | 0.866 [0.836, 0.894] | 0.763 [0.712, 0.812] | 0.863 [0.827, 0.898] | -0.014* [-0.028, -0.001] p 0.036 | -0.000 [-0.021, +0.020] p 0.994 | -0.017* [-0.029, -0.007] p 0.002 | +0.027* [+0.004, +0.051] p 0.027 | 1.000 |

### final_v2 (test split, 142 questions)

The whole system on the held-out test split, retrieval only. Kept components build on each other (dense, then hybrid, then MedCPT reranking). Each "not kept" row is one change to the MedCPT row and its "vs previous" column compares it with that row. Every setting was chosen on the dev split. Same configurations as final_v1, re-scored after every paper any row put in a top 20 was judged (final_v1 had every top 10 judged), so recall@20 counts no unjudged paper as not relevant.

Command: `uv run medrag eval ablation --grid final_v2 --split test --reuse --no-latency --record` · commit `3a3c709` · 2026-12-23

| Step | ndcg@10 | recall@10 | recall@20 | Δ ndcg@10 vs previous | Δ ndcg@10 vs first | Δ recall@20 vs previous | Δ recall@20 vs first | judged@10 |
|---|---|---|---|---|---|---|---|---|
| baseline: dense (bge-base) | 0.846 [0.812, 0.879] | 0.727 [0.672, 0.784] | 0.821 [0.780, 0.863] | — | — | — | — | 1.000 |
| + hybrid (BM25, weighted 0.6) | 0.850 [0.820, 0.880] | 0.727 [0.674, 0.783] | 0.835 [0.794, 0.875] | +0.004 [-0.007, +0.015] p 0.449 | same | +0.014 [-0.005, +0.034] p 0.173 | same | 1.000 |
| + MedCPT rerank @30 (production) | 0.859 [0.830, 0.887] | 0.750 [0.699, 0.801] | 0.856 [0.818, 0.893] | +0.009 [-0.004, +0.022] p 0.188 | +0.013 [-0.005, +0.031] p 0.160 | +0.021 [+0.001, +0.043] p 0.050 | +0.035* [+0.008, +0.063] p 0.013 | 1.000 |
| + multi-query rewriting (not kept) | 0.861 [0.833, 0.889] | 0.754 [0.702, 0.806] | 0.856 [0.818, 0.893] | +0.002 [-0.003, +0.008] p 0.493 | +0.015 [-0.003, +0.033] p 0.098 | +0.000 [-0.017, +0.017] p 0.967 | +0.035* [+0.006, +0.065] p 0.020 | 1.000 |
| fine-tuned embedder instead of bge-base (not kept) | 0.865 [0.838, 0.892] | 0.771 [0.720, 0.821] | 0.861 [0.824, 0.897] | +0.006 [-0.002, +0.016] p 0.166 | +0.019 [+0.000, +0.039] p 0.056 | +0.005 [-0.024, +0.035] p 0.740 | +0.040* [+0.003, +0.077] p 0.034 | 1.000 |
| fine-tuned MiniLM-L12 instead of MedCPT (not kept) | 0.845 [0.814, 0.876] | 0.723 [0.667, 0.778] | 0.835 [0.795, 0.875] | -0.014* [-0.027, -0.001] p 0.038 | -0.001 [-0.021, +0.019] p 0.950 | -0.020* [-0.033, -0.009] p 0.000 | +0.014 [-0.013, +0.043] p 0.326 | 1.000 |

Notes. Same configurations as final_v1, re-scored after the judge graded every paper any row put in a top 20
(1,204 new labels: 1,099 not relevant, 85 relevant, 20 highly relevant; 9,944 labels in total). judged@20 is
1.000 for every row here; under final_v1's labels it was 0.787 for dense and 0.882 for the MedCPT row. final_v1
judged only top-10 papers, so unlabelled papers at ranks 11–20 counted as not relevant, and dense search had
the most of them. With them judged, the MedCPT row's recall@20 gain over dense is +0.035 (p 0.013) instead of
+0.043, and the hybrid step's own recall@20 gain (+0.014, p 0.173) is no longer significant. The MedCPT row
here uses the newest complete run of that configuration (20261223-134201, in-memory store; top-10 papers
identical to the Qdrant run for 139 of 142 questions). Labels: `uv run python scripts/pool_runs.py <the seven
runs> --depth 20 --shard i/6`, then the same command without `--shard` until nothing is left. Use this table
for recall@20; final_v1 stays as recorded.

## Training data for fine-tuning

Details and examples: `docs/TRAINING_DATA_CARD.md`. Commit `133218f`, 2026-12-23.

| Measurement | Value | Command |
|---|---|---|
| Passages sampled (stratified, one per paper) | 24,000 of 262,896 eligible | `uv run medrag trainset sample` |
| Queries generated (Qwen3-4B-Instruct-2507, 3 styles) | 72,000; 11.13 GPU hours on Kaggle T4 (transformers, fp16) | `scripts/kaggle_generate.py run --plan full` |
| Kept by the rule checks | 69,472 (96.5%) | `uv run medrag trainset filter --job full` |
| Own paper in hybrid top 1 / 20 (round trip) | 0.882 / 0.988 | `uv run medrag trainset roundtrip --job full` |
| Rows written (train / validation) | 64,554 / 3,430 | `uv run medrag trainset export --job full --abs-threshold 0 --margin 0` |
| Held-out PMIDs found in training / evaluation questions found | 0 / 0 | `uv run pytest tests/test_trainset_no_leakage.py` |
| MedCPT scoring of 1,442,070 pairs | 1.36 GPU hours (2× T4, fp16) | `scripts/kaggle_ce_score.py run` |
| Raw candidates judged to answer the query (150 queries, 900 candidates) | 6.2% (partly relevant 30.7%) | `scripts/judge_negatives.py label --job full` |
| Kept negatives judged to answer the query (logit < 0 and below the positive) | 1.3% (partly relevant 19.9%), 68.1% kept | `scripts/judge_negatives.py report --job full` |
| Same, skipping the top 3 ranks instead | 3.9%, 67.8% kept | same |
| Positives judged to answer their query | 147 / 150 (3 partly) | same |
| Manual audit, 100 training rows (model reviewer standing in for the owner) | good 90, borderline 10, bad 0; good share 0.90 [0.83, 0.95] | `scripts/audit_training_pairs.py report` |

## Error analysis (test split)

Retrieval: hybrid + MedCPT@30, retrieval only, 8,672 labels (row R11, `artifacts/eval/runs/20261223-120454_hybrid_medcpt_test`).
Answers: the answered hybrid + MedCPT run (row R8, `artifacts/eval/runs/20261222-182032_hybrid_medcpt_test`),
judged by Nemotron 3 Ultra. Counts below come from those per-question files.

Retrieval by question type (108 answerable questions):

| Type | Questions | Relevant papers per question | Recall@10 | Best possible recall@10 | Recall@20 | nDCG@10 |
|---|---|---|---|---|---|---|
| numeric | 24 | 1.5 | 0.951 | 1.000 | 0.965 | 0.958 |
| single_fact | 34 | 2.1 | 0.887 | 1.000 | 0.920 | 0.909 |
| yes_no | 27 | 3.3 | 0.754 | 0.991 | 0.847 | 0.843 |
| synthesis | 23 | 15.6 | 0.545 | 0.682 | 0.766 | 0.798 |

Recall@10 by number of relevant papers: 1 paper 1.000 (41 questions), 2–5 0.773 (40), 6–10 0.624 (9), more than
10 0.464 (18). Of 553 relevant (question, paper) pairs, 236 are outside the top 10 and 132 outside the top 20.

Answers (142 test questions: 108 answerable, 26 to abstain on, 8 to refuse):

| Outcome | Count | Example |
|---|---|---|
| Correct answer | 84 | |
| Correct, but one claim not supported by the passages | 1 | |
| Partially correct (a key fact left out) | 19 | 9 synthesis, 8 yes/no, 2 single-fact; for 10 of them the passages lacked some relevant papers (context recall < 1) |
| Wrong answer | 3 | q0108: reports 56.5% detection where the gold answer says 40% for the same cohort (two numbers in one abstract); q0152, q0167: synthesis answers built on other papers |
| Abstained although the passages held the answer | 1 | q0143 (pomalidomide in extramedullary myeloma): the passage covered a mixed regimen and the model judged it off-topic |
| Answered an unanswerable question | 1 | q0219 asks about "fluraxetine" (an invented drug); the answer describes fluoxetine |
| Correct abstentions (of 26) / refusals (of 8) | 25 / 8 | |

Synthesis questions get 4–6 passages for a median of 15.6 relevant papers: mean context recall 0.379 on the 22
answered ones (11 correct, 9 partial, 2 wrong).

Failure categories and what would fix each:

1. **Broad questions with many relevant papers** (synthesis; recall@10 0.545 of a possible 0.682). The answer
   sees 4–6 passages. Fix: give synthesis questions more passages (10–15 short ones) or a map-reduce answer
   over the top 20; detect the type from the question.
2. **Leaving a fact out** (19 partial). Mostly yes/no and synthesis answers that state the finding but drop a
   number or a second finding. Fix: a prompt that asks for the key number of every cited finding; a check
   that each passage used is reflected in the answer.
3. **Mixing numbers inside one abstract** (q0108). Fix: quote the number's sentence in the citation, and
   have the support check compare numbers exactly.
4. **Name confusion** (q0219: "fluraxetine" → fluoxetine). Fix: an exact-match check that each drug or gene
   named in the question appears in a cited passage before answering.
5. **Relevant papers below rank 20** (132 pairs). Fix: deeper first stage for the reranker only when the
   question is broad (depth 30 is the measured best on dev for the average question).

## Fine-tuned embedder (bge-base-en-v1.5)

Training: `notebooks/train_embedder.ipynb` on free Kaggle T4 GPUs (`scripts/kaggle_train_embedder.py`), 1 epoch,
learning rate 2e-5 (one run 1e-5), warm-up 10%, max length 512, query prefix kept, cached multiple-negatives
ranking loss (in-batch negatives + mined hard negatives), mini-batch 32. Checkpoint chosen on the synthetic
validation split, or on the golden dev questions for runs marked "dev-selected" (their dev numbers are
therefore optimistic). Data: `docs/TRAINING_DATA_CARD.md`. Training time of the 8 trained runs below: 6.46 T4
hours (23,251 train seconds summed); cost 0.

Golden pools: per question, baseline dense top 100 + BM25 top 100 + every labelled paper (dev: 70 questions,
12,462 chunks; test: 108 questions, 18,307 chunks). Paired differences against the base model, 95% bootstrap
interval, permutation p.

| Run | Hard neg. | Batch | Train rows | Temperature | Dev-selected | Validation nDCG@10 | Dev pool nDCG@10 | Δ vs base (p) | Train s |
|---|---|---|---|---|---|---|---|---|---|
| base (no training) | — | — | — | — | — | 0.9749 | 0.8072 | — | — |
| inbatch | 0 | 128 | 64,554 | 0.05 | no | 0.9839 | 0.7945 | −0.0126 (0.341) | 2,741 |
| hn1 | 1 | 128 | 64,554 | 0.05 | no | 0.9893 | 0.7973 | −0.0098 (0.384) | 4,644 |
| hn1-n20k | 1 | 128 | 20,000 | 0.05 | no | 0.9866 | 0.8096 | +0.0024 (0.818) | 1,681 |
| hn1-n5k | 1 | 128 | 5,000 | 0.05 | no | 0.9822 | 0.8193 | +0.0121 (0.333) | 478 |
| hn1-n20k-lr1e5 | 1 | 128 | 20,000 | 0.05 | yes | 0.9838 | 0.8128 | +0.0056 (0.661) | 1,694 |
| hn5-n20k | 5 | 64 | 19,097 | 0.05 | yes | 0.9829 | 0.8038 | −0.0034 (0.791) | 2,895 |
| hn5-n20k-t02 | 5 | 64 | 19,097 | 0.02 | yes | 0.9886 | 0.8224 | +0.0152 [−0.0041, +0.0360] (0.148) | 3,844 |
| hn1-b32 (batch 32) | 1 | 32 | 64,554 | 0.05 | no | 0.9878 | 0.7830 | −0.0242 (0.094) | 5,276 |
| MedCPT bi-encoder (no training) | — | — | — | — | — | 0.8873 | 0.6575 | −0.1496 (0.0001) | — |

Learning curve (1 hard negative, same settings): 5,000 rows 0.8193 → 20,000 rows 0.8096 → 64,554 rows 0.7973 on
dev, while validation rose 0.9822 → 0.9866 → 0.9893. The first batch-32 attempt, with the plain (not cached)
loss, ran out of GPU memory (14.5 GiB); the hn1-b32 row is the rerun with the cached loss.

Held-out checks, paired against base (commands: `scripts/kaggle_benchmark.py upload --embed hn5-n20k-t02-golden
--model hn5-n20k-t02-golden --model hn1-n5k`, `run`, `fetch --vectors`; commit 47fea0e):

| Set (questions) | Measure | base | hn5-n20k-t02 | Δ [95% CI] (p) | hn1-n5k | Δ (p) |
|---|---|---|---|---|---|---|
| Golden test pool (108) | nDCG@10 | 0.8774 | 0.8727 | −0.0046 [−0.0200, +0.0102] (0.548) | 0.8688 | −0.0086 (0.323) |
| Golden test pool (108) | recall@20 | 0.8603 | 0.8618 | +0.0015 [−0.0212, +0.0245] (0.904) | 0.8316 | −0.0287 [−0.0534, −0.0067] (0.016) |
| SciFact (300), dense | nDCG@10 | 0.7417 | 0.7440 | +0.0022 (0.809) | 0.7388 | −0.0029 (0.770) |
| NFCorpus (323), dense | nDCG@10 | 0.3742 | 0.3833 | +0.0090 (0.137) | 0.3820 | +0.0078 (0.188) |
| TREC-COVID (50), dense | nDCG@10 | 0.7818 | 0.7375 | −0.0443 [−0.0765, −0.0148] (0.005) | 0.7998 | +0.0180 (0.343) |
| SciFact, hybrid 0.6 | nDCG@10 | 0.7673 | 0.7583 | −0.0090 (0.213) | 0.7635 | −0.0038 (0.634) |
| NFCorpus, hybrid 0.6 | nDCG@10 | 0.3777 | 0.3851 | +0.0074 (0.153) | 0.3814 | +0.0037 (0.499) |
| TREC-COVID, hybrid 0.6 | nDCG@10 | 0.7825 | 0.7602 | −0.0223 (0.086) | 0.8088 | +0.0262 (0.107) |

Full corpus (299,573 chunks re-embedded on a Kaggle T4; exact search over the new vectors, `scripts/eval_ft_embedder.py`),
test split, rows R10–R13 above. Before scoring, the 356 papers the fine-tuned runs put in a top 10 without a
label were judged (`scripts/pool_runs.py`; 27 relevant, 2 highly relevant), so judged@10 = 1.000 for all four runs.

| Pipeline | Measure | base | fine-tuned | Δ [95% CI] | p |
|---|---|---|---|---|---|
| dense | nDCG@10 | 0.866 | 0.871 | +0.006 [−0.010, +0.021] | 0.487 |
| dense | recall@20 | 0.838 | 0.857 | +0.019 [−0.007, +0.046] | 0.164 |
| hybrid + MedCPT rerank | nDCG@10 | 0.880 | 0.887 | +0.007 [−0.002, +0.018] | 0.143 |
| hybrid + MedCPT rerank | recall@10 | 0.795 | 0.819 | +0.024 [+0.000, +0.051] | 0.065 |

Scored with the labels before that pooling (judged@10 of the fine-tuned runs 0.81 dense, 0.91 hybrid), the same
runs gave dense nDCG@10 −0.007 (p 0.388) and pipeline nDCG@10 −0.001 (p 0.823): unjudged papers count as wrong.

Not adopted: no held-out gain is significant, the dev-selected model lost ground on TREC-COVID, and switching
means re-embedding the corpus. The system keeps bge-base-en-v1.5.

## Fine-tuned reranker (cross-encoder)

Training: `notebooks/train_reranker.ipynb` on free Kaggle T4 GPUs (`scripts/kaggle_train_reranker.py`). Data: the
64,554 synthetic training queries (`docs/TRAINING_DATA_CARD.md`), each with its positive passage and 7 hard
negatives mined by the hybrid first stage (the one in production) and screened for false negatives; teacher
scores from MedCPT-Cross-Encoder on every pair (500,483 pairs). 1 epoch, learning rate 2e-5, warm-up 10%, max
length 512, checkpoint chosen on the synthetic validation queries. Students start from MS MARCO MiniLM
cross-encoders. Training time of the 4 trained runs: 3.73 T4 hours (13,434 train seconds summed); cost 0.

Golden dev questions (70 answerable), each question's first-stage top 30 chunks re-ordered by the model;
paired differences with the 95% bootstrap interval and permutation p.

| Reranker | Size | Trained | Loss | nDCG@10 | recall@10 | Δ nDCG@10 vs no rerank (p) | Δ vs MedCPT (p) | Train s |
|---|---|---|---|---|---|---|---|---|
| none (hybrid first stage) | — | — | — | 0.8348 | 0.6625 | — | −0.0112 (0.281) | — |
| MedCPT-Cross-Encoder | 110M | no | — | 0.8460 | 0.6984 | +0.0112 [−0.0084, +0.0310] (0.281) | — | — |
| ms-marco-MiniLM-L6-v2 | 22M | no | — | 0.8001 | 0.6398 | −0.0348 (0.001) | −0.0459 (0.001) | — |
| ms-marco-MiniLM-L12-v2 | 33M | no | — | 0.7980 | 0.6299 | −0.0368 (0.001) | −0.0480 (0.000) | — |
| l6-bce | 22M | yes | binary cross-entropy on 0/1 labels (pointwise) | 0.8146 | 0.6384 | −0.0202 (0.094) | −0.0314 (0.010) | 2,527 |
| l6-mse | 22M | yes | MSE to MedCPT's scores (pointwise distillation) | 0.8141 | 0.6313 | −0.0207 (0.071) | −0.0319 (0.007) | 2,515 |
| l6-listnet | 22M | yes | ListNet to MedCPT's scores per query (listwise distillation) | 0.8121 | 0.6297 | −0.0227 (0.048) | −0.0339 (0.008) | 2,191 |
| l12-mse | 33M | yes | MSE to MedCPT's scores | 0.8179 | 0.6349 | −0.0169 (0.119) | −0.0280 [−0.0476, −0.0100] (0.005) | 6,201 |

Fine-tuning moved each student up (l12-mse vs untrained L12 +0.0200 [+0.0003, +0.0404], p 0.059; the L6 runs
+0.012 to +0.015, p 0.17–0.26) but none reached MedCPT, or the first stage without reranking. On the test split
the best student (l12-mse) is below MedCPT: nDCG@10 −0.014 (p 0.036), recall@20 −0.017 (p 0.002) (Ablation
summary, final_v1). Not adopted: production keeps MedCPT-Cross-Encoder. Run logs: `artifacts/runs/reranker/`.

## Reranker on a small CPU (2 threads)

The free demo host has 2 CPU cores and no GPU. MedCPT-Cross-Encoder timed per question on the CI fixture's
first-stage candidates (70 dev questions; `uv run medrag eval gate latency --threads 2 --depths 10,20,30`, run
by the manual workflow `rerank-latency.yml` on GitHub-hosted x86 runners). The runners' CPUs differ from run to
run, so float32 and int8 (dynamic quantisation of the linear layers, `retrieval.rerank.quantize`) are compared
only inside one run.

| Run | CPU | Precision | depth 10 p50 / p95 (ms) | depth 20 | depth 30 |
|---|---|---|---|---|---|
| 51333445730 | AMD EPYC 9V74 | float32 | 4,779 / 5,480 | 9,565 / 10,447 | 13,756 / 15,964 |
| 51333445730 | AMD EPYC 9V74 | int8 | 2,056 / 2,413 | 3,994 / 4,446 | 5,810 / 6,894 |
| 51333430712 | AMD EPYC 7763 | float32 | 5,233 / 6,078 | 10,714 / 11,635 | 15,256 / 17,783 |
| 51333430712 | AMD EPYC 7763 | int8 | 3,635 / 4,246 | 7,072 / 7,966 | 10,355 / 12,280 |
| 51322101231 | Intel Xeon Platinum 8573C | float32 | 3,145 / 3,629 | 5,826 / 6,727 | 8,433 / 9,895 |
| 51326614486 | Intel Xeon 6975P-C | int8 | 1,395 / 1,723 | 2,892 / 3,178 | 4,239 / 4,966 |

The CI fixture is every paper judged for the dev questions: 4,077 PMIDs in `eval/ci/fixture_pmids.txt`, giving
4,072 documents (5 not returned by NCBI or removed by the ingest filters) and 4,965 chunks (`uv run medrag eval gate build`, 2026-12-23).

Quality of the same settings on the CI fixture (the papers judged for the dev questions; `uv run medrag eval
gate run` with `MEDRAG_RETRIEVAL__RERANK__DEPTH` and `MEDRAG_RETRIEVAL__RERANK__QUANTIZE`; float32 on the
laptop, int8 on the runners; the gate's thresholds are recall@10 0.6753 and nDCG@10 0.8259):

| Setting | recall@10 | nDCG@10 | Gate |
|---|---|---|---|
| no reranking (first stage) | 0.6518 | — | — |
| float32 @10 | 0.6518 | 0.8315 | fails (recall) |
| float32 @20 | 0.6961 | 0.8473 | passes |
| float32 @30 (evaluated setting) | 0.6953 | 0.8459 | passes |
| int8 @10 | 0.6518 | 0.8293 | fails (recall) |
| int8 @20 (demo setting) | 0.6879 | 0.8337 | passes |
| int8 @30 | 0.6694 | 0.8241 | fails |

int8 is 2.3–2.4× faster than float32 on the EPYC 9V74 and 1.4–1.5× faster on the older EPYC 7763: the gain
depends on the CPU's int8 instructions, so the demo host's own CPU decides. Reranking 10 passages cannot change
recall@10. int8 costs 0.002 (depth 10), 0.014 (depth 20) and 0.022 (depth 30) nDCG@10. The demo runs
int8 at depth 20 (`deploy/space/Dockerfile`); every evaluated number in this file is float32 at depth 30.

## In-memory index (no Qdrant server)

For hosts that cannot run a Qdrant server, `index.qdrant_url: memory` keeps every chunk vector (float32) and
payload in the process and searches exactly (`src/medrag/index/memory.py`). Test split, hybrid + MedCPT@30,
retrieval only, both runs scored with the same labels; Apple M3:

| Store | recall@10 | recall@20 | nDCG@10 | MRR@10 | first stage p50 (ms) | process peak memory | Run |
|---|---|---|---|---|---|---|---|
| Qdrant (HNSW, int8 scalar quantisation + rescoring) | 0.7937 | 0.8799 | 0.8797 | 0.9954 | 61.0 | (Qdrant in Docker) | artifacts/eval/runs/20261223-120454_hybrid_medcpt_test |
| in memory, exact, float32 | 0.7937 | 0.8799 | 0.8797 | 0.9954 | 66.5 | 2.80 GB | artifacts/eval/runs/20261223-134201_hybrid_medcpt_test |

Top-10 paper lists are identical for 139 of 142 questions. With float16 vectors the same run gave the same
metrics within 0.001 but the first stage took 386 ms (p50): numpy has no fast float16 path on CPU (exact search
over 299,573 × 768 vectors: float32 18.4 ms, float16 329.3 ms, 10 random queries). Command: `MEDRAG_INDEX__QDRANT_URL=memory
/usr/bin/time -l uv run medrag eval --config hybrid_medcpt --split test --no-generate --no-judge --no-record`.

## Reproducibility (fresh clone to a cited answer)

The README's "Quick start" commands run in order on a fresh clone of the public repository (commit `35da66e`),
Apple M3, 8 GB, 2026-12-23. uv's package cache and the Hugging Face model cache were already filled, so no
wheels or model weights were downloaded; Qdrant was already running (its start-up is not included). A
separate collection was used and deleted afterwards. Each step is timed in whole seconds, so the steps add up
to 313 and the total, timed once, is 314.

| Step | Seconds |
|---|---|
| `git clone` | 21 |
| `make install` | 2 |
| `medrag doctor` | 4 |
| `medrag ingest --limit 2000` | 64 |
| `medrag chunk` (2,228 chunks) | 2 |
| `medrag embed` (MPS; encoding the 2,228 chunks took 157.9 s, 14.1 chunks/s; the rest is start-up and model load) | 188 |
| `medrag index` | 4 |
| `medrag bm25-index` | 1 |
| `medrag search` | 12 |
| `medrag ask` (answer with 2 citations, both valid) | 15 |
| **Total** | **314** |

## Serving (HTTP service on the laptop)

Apple M3, 8 GB RAM, 2026-12-23. Configuration of the time: hybrid retrieval (bge-base + BM25), MedCPT
cross-encoder over the top 30, providers Groq → NVIDIA → Gemini, one retrieval slot. Service started with
`MEDRAG_SERVE__RATE_PER_MINUTE=100000 MEDRAG_SERVE__RATE_BURST=1000 MEDRAG_SERVE__LLM_DISK_CACHE=false
medrag serve`. Questions: golden questions whose expected outcome is an answer.

Load test (`scripts/load_test.py --concurrency 1 2 4 8 --search-requests 20 --ask-questions 12
--ask-skip 12 --ask-concurrency 2`):

| Scenario | Concurrency | Requests OK | Errors | Throughput (req/s) | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|---|
| search (retrieval + rerank) | 1 | 20 | 0 | 0.592 | 1,394.1 | 3,240.9 | 3,316.8 |
| search | 2 | 20 | 0 | 0.539 | 3,398.3 | 5,150.4 | 5,377.9 |
| search | 4 | 20 | 0 | 0.472 | 8,292.0 | 10,117.9 | 10,124.6 |
| search | 8 | 20 | 0 | 0.424 | 17,932.5 | 20,470.1 | 20,783.3 |
| ask, new questions (real model calls) | 2 | 12 | 0 | 0.240 | 5,851.0 | 16,388.6 | 19,744.9 |
| ask, cached | 1 | 40 | 0 | 588.2 | 1.0 | 2.5 | 7.0 |
| ask, cached | 8 | 40 | 0 | 885.1 | 5.2 | 14.9 | 18.8 |

Per stage for the 12 new questions (service timings): retrieve p50 1,721 ms (p95 2,552); model start to
first token p50 1,184 ms (p95 1,586); whole model reply p50 4,133 ms (p95 13,650); first answer text at the
client p50 3,387 ms (p95 4,316). Answers came from Groq (3) and NVIDIA (9): Groq's free tier allows 8,000
tokens a minute, so after about two answers the next provider takes over. Before that spill-over existed,
the same test gave p50 54,988 ms and 0.042 requests/s.

Where retrieval time goes (`scripts/profile_retrieval.py --n 20`, one question at a time, p50 ms):

| Step | Apple GPU (MPS) | CPU |
|---|---|---|
| Embed question | 25.6 | 26.2 |
| Dense search (Qdrant) | 66.3 | 46.6 |
| BM25 | 15.8 | 10.6 |
| Fuse + fetch chunks | 9.8 | 10.6 |
| Rerank 30 (MedCPT cross-encoder) | 1,310.6 | 2,984.7 |
| Total | 1,441.8 | 3,086.6 |

The cross-encoder is 91% (GPU) and 97% (CPU) of retrieval time: the bottleneck. Throughput does not grow
with concurrency because one retrieval saturates the machine; extra requests queue (and get HTTP 503 after
20 s).

Failure tests (real service, invalid keys set on purpose):

| Case | Result |
|---|---|
| Groq key invalid | 4/4 answered by NVIDIA; Groq's circuit breaker open after 3 failures |
| All three keys invalid | status `error`, `degraded: true`, 4 papers returned with a "models unavailable" message, 4.2 s |

Docker (`docker compose up -d api`, image 2.2 GB, built in 4 min 46 s): healthy 353 s after a cold start
(both models downloaded on first start); one streamed answer with a checked citation. Warm searches took
about 18.4 s because Docker Desktop's VM on this laptop has 2 CPUs and 1.5 GB shared with other
containers: the model weights are paged in from disk on each request (over 7 GB of block reads during the
test). The same code runs search in 3.1 s natively on the CPU.

Semantic cache check (bge-base query vectors, 10 paraphrase pairs and 10 near-miss pairs written by hand):
paraphrases cosine median 0.900 (min 0.842); near-misses median 0.912 (max 0.989, "adults over 75" vs
"under 75"). At 0.94: 3 paraphrases served, 1 near-miss wrongly served; at 0.97: 0 and 1. The semantic cache
is off by default.

Output support check (share of a cited sentence's content words found in its cited passages, 23 real
answers, 98 cited sentences): median 0.68; flagged below 0.4: 1 sentence. The same sentences moved to cite a
random other passage: median 0.13; caught below 0.4: 19 of 19.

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

## Answer pipeline smoke runs (14 hand-written questions, not an evaluation)

`scripts/smoke_questions.tsv`: 9 questions the corpus answers, 3 it does not (off-topic, invented disease,
a topic the corpus lacks), 2 personal-advice questions. "Expected" counts questions that got the intended
behaviour (answered / abstained / refused). "Fully cited" counts answers whose every citation matched a
passage and that cited at least one. Model time excludes the wait for the local tokens-per-minute limiter.
Counts were re-produced from the LLM cache at commit `0d2ec85` (0 new calls); model times and waits come
from the first, uncached run of the same command at the commit shown in "Timed at". Retrieval score floor
off (`--min-score none`), fallback off, temperature 0, `max_tokens` 1,024, 20 chunks retrieved.

| ID | Date | Model (provider) | Prompt | Passages / budget | Expected | Fully cited | Cut off | Mean prompt / reply (reasoning) tokens | Model time p50 / p95 (ms) | Limiter wait mean (ms) | Timed at | Commit | Command |
|----|------|------------------|--------|-------------------|----------|-------------|---------|----------------------------------------|---------------------------|------------------------|----------|--------|---------|
| A1 | 2026-12-17 | gpt-oss-120b (Groq) | answer_v1 | 6 / 2,500 | 13/14 | 9/9 | 0 | 2,512 / 172 (46) | not split from wait | not recorded | 9f2e8df | 0d2ec85 | `uv run python scripts/ask_batch.py scripts/smoke_questions.tsv --min-score none --label groq-v1-p6` |
| A2 | 2026-12-17 | gpt-oss-120b (Groq) | answer_v1 | 10 / 5,000 | 13/14 | 9/9 | 0 | 4,352 / 200 (46) | 1,445 / 2,204 | 38,397 | 642fcc5 | 0d2ec85 | same + `--passages 10 --context-tokens 5000 --label groq-v1-p10` |
| A3 | 2026-12-17 | gpt-oss-120b (Groq) | answer_json_v1 | 6 / 2,500 | 14/14 | 9/9 | 0 | 2,578 / 149 (41) | 1,171 / 4,916 | 22,340 | 642fcc5 | 0d2ec85 | same + `--prompt answer_json_v1 --label groq-json-p6` |
| A4 | 2026-12-17 | gpt-oss-20b (Groq) | answer_v1 | 6 / 2,500 | 12/14 | 8/8 | 0 | 2,512 / 160 (35) | 1,090 / 1,379 | 22,936 | ba7b657 | 0d2ec85 | `MEDRAG_LLM__PROVIDERS__GROQ__MODEL=openai/gpt-oss-20b` + same + `--label groq20b-answer_v1` |
| A5 | 2026-12-17 | gpt-oss-20b (Groq) | answer_json_v1 | 6 / 2,500 | 12/14 | 8/8 | 0 | 2,578 / 170 (40) | 919 / 1,205 | 23,247 | ba7b657 | 0d2ec85 | as A4 + `--prompt answer_json_v1 --label groq20b-answer_json_v1` |
| A6 | 2026-12-17 | gemini-3.5-flash-lite (Google) | answer_v1 | 6 / 2,500 | 13/14 | 8/8 | 0 | 2,555 / 105 (0) | 1,366 / 2,016 | 3,935 | 642fcc5 | 0d2ec85 | same + `--provider gemini --label gemini35-v1-p6` |
| A7 | 2026-12-17 | nemotron-3-ultra (NVIDIA), thinking on | answer_v1 | 6 / 2,500 | 13/14 | 7/8 (1 error: empty reply) | 4 | 2,558 / 674 (580) | 18,704 / 34,444 | 0 | ba7b657 | ba7b657 | same + `--provider nvidia --label nvidia-v1-p6` (before the thinking-off config) |
| A8 | 2026-12-17 | nemotron-3-ultra (NVIDIA), thinking off | answer_v1 | 6 / 2,500 | 14/14 | 9/9 | 0 | 2,558 / 172 (0) | 5,037 / 9,305 | 57 | 0d2ec85 | 0d2ec85 | same + `--provider nvidia --label nvidia-nothink-v1-p6` |

Which passage positions the model cited (A1, 6 passages): 1 ×8, 2 ×6, 3 ×6, 4 ×4, 5 ×3. With 10 passages
(A2): 1 ×8, 2 ×8, 3 ×5, 4 ×5, 5 ×4, 6 ×1, 7 ×3, 8 ×3, 9 ×1, 10 ×1 (9 of 39 citations in positions 6–10).
Characters per prompt token, from the providers' own counts: 3.69–4.10.

## Abstention by retrieval score (top-1 dense score, bge-base, 32 labelled queries)

| ID | Date | Answerable top-1 range (n) | Unanswerable top-1 range (n) | Threshold: answerable rejected / unanswerable let through | Commit | Command |
|----|------|----------------------------|------------------------------|-----------------------------------------------------------|--------|---------|
| S1 | 2026-12-17 | 0.691–0.881 (20) | 0.536–0.715 (12) | 0.55: 0/10 · 0.60: 0/9 (used) · 0.65: 0/6 · 0.70: 1/1 · 0.72: 1/0 · 0.75: 2/0 | 51379b4 | `uv run python scripts/score_gap.py scripts/score_gap_questions.tsv` |
