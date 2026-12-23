# MedRAG: technical report

Question answering over PubMed abstracts with checked citations, built and evaluated at zero cost.
Every number below links to the section of [RESULTS.md](RESULTS.md) that holds its row, command and commit.

## 1. Summary

MedRAG answers research questions from 264,503 PubMed abstracts ([corpus build][corpus]). A hybrid
first stage (dense `bge-base-en-v1.5` + BM25) feeds a medical cross-encoder (MedCPT) that re-orders the top
30 chunks; six papers go to a free hosted language model, and code checks every citation. On 108 held-out
answerable questions with every top-20 paper judged, the production pipeline reaches nDCG@10 0.859 and
recall@20 0.856, against 0.846 and 0.821 for dense search alone; the recall@20 gain (+0.035, p 0.013) is the
most reliable result in the project ([final_v2][final2]). With labels pooled only to depth 10 the same gain
had looked like +0.043; judging ranks 11–20 shrank it (section 5). Answers score 0.875 for
correctness, with 25 of 26 unanswerable questions abstained on and 8 of 8 personal-advice questions refused
([R8][rows], [error analysis][errors]). Fine-tuning the embedder and distilling the reranker on 64,554
synthetic queries did not beat the off-the-shelf models ([embedder][ft-emb], [reranker][ft-rr]), and that
negative result is reported with the same statistics as the positive ones.

## 2. Problem

Researchers and clinicians ask questions such as "Does metformin use lower the risk of colorectal cancer?"
whose answers are spread across recent papers. A useful assistant must (1) find the right papers, (2) say
what they report without adding claims, (3) cite each claim so it can be checked, (4) say "the papers do not
answer this" instead of guessing, and (5) refuse personal medical advice.

Constraints that shaped every choice: no paid service and nothing that needs a payment card; an Apple M3
laptop with 8 GB of memory, with heavy jobs on free Kaggle GPUs; and no number reported unless a run in the
repository produced it.

The corpus is one year of literature on purpose (mostly 2025): the answering model's training data ends
before it, so it cannot answer from memory, and the evaluation measures retrieval rather than recall of
facts the model already knows.

## 3. Data

**Corpus.** Ten PubMed baseline files are downloaded, checked against NLM's checksums, parsed one article at a
time and filtered (no abstract, retracted, notices, non-English, duplicates). The full build gives 264,503
documents in 198 s with a peak of 524 MB ([corpus build][corpus]). Rules, counts and biases are in the
[data card](DATA_CARD.md).

**Chunks.** A paper stays one chunk when its title and abstract fit the embedder's window; otherwise it is
split into equal sentence windows with one sentence of overlap: 299,573 chunks, median 341 tokens, nothing
truncated ([chunking, K2][chunking]). The alternatives (cutting at 510 tokens, fixed 256-token windows,
3-sentence windows) either lose text (3.3% of tokens for the first) or multiply the chunk count by 1.9–4.8
([chunking, K1–K4][chunking]).

**Question set.** 236 questions in six types (single fact, yes/no, numeric, synthesis over several papers,
unanswerable, personal advice), split into dev (94) for tuning and test (142) for reporting. The test split
has 108 answerable, 26 unanswerable and 8 personal-advice questions ([error analysis][errors]). Questions were
drafted by one model family from sampled abstracts and screened by two others; they are model-reviewed, not
human-reviewed.

**Relevance labels.** Labels come from pooling: for each question, the top papers of every search method are
graded 0/1/2 by a judge model from a third family. Each time a new method was added, every paper it put in a
top 10 without a label was judged before any comparison. The label set grew from 3,443 (dense only) to 6,203
(with BM25 and hybrid) to 8,672 (with reranking and the fine-tuned models), and to 9,944 when every paper in
the final runs' top 20s was judged ([results intro, R1, R2, R10][rows], [final_v2][final2]).

**Training data.** 24,000 passages sampled across topics, study types and years; a 4-billion-parameter open
model on Kaggle wrote three queries for each (72,000; 11.13 GPU hours); rule checks kept 69,472 (96.5%); the
export has 64,554 training and 3,430 validation rows, each with hard negatives from the hybrid first stage
screened by MedCPT. The judge found 6.2% of raw candidate negatives actually answered their query, and 1.3%
after screening. No paper or question used in any evaluation is in the data (a test proves it)
([training data][trainset]; [training data card](TRAINING_DATA_CARD.md)).

## 4. System

![Architecture](architecture.svg)

**Indexing.** Chunks are embedded with `bge-base-en-v1.5` on a free Kaggle T4 (299,573 chunks at 123.8 chunks/s,
2,420 s; [embedding speed, E1][embedding]). Qdrant stores int8 copies of the vectors in memory (HNSW, m 16)
and rescores with the float32 originals on disk: 0.994 of the exact top 10 at ef 128, 1.82 ms p50 per search,
441 MiB ([dense index, I1][dense]). A BM25 index with biomedical tokenisation searches in 7.8 ms p50
([search latency][latency]). For hosts without a Qdrant server, an in-memory exact search gives identical
test metrics (recall@10 0.7937, nDCG@10 0.8797 for both stores) at 2.80 GB peak memory ([in-memory index][memory]).

**Retrieval.** Dense and BM25 run in parallel, 100 candidates each, fused by a weighted score (0.6 on dense);
the hybrid first stage takes 49.8 ms p50 ([search latency][latency]). MedCPT-Cross-Encoder reads the question
with each of the top 30 chunks and re-orders them. Depth 30 was chosen on dev: depth 50 was no better
(−0.002, p 0.75) and slower ([reranker choice][rerank-choice]).

**Generation.** Chunks of the same paper merge; the best six papers (about 2,500 tokens) go to
`openai/gpt-oss-120b` on Groq's free tier with numbered labels and a versioned prompt that asks for an answer
only from them, citing `[n]`. Code then checks that every cited number is a paper the model received, and
a support check flags cited sentences whose content words are missing from their passages (median overlap
0.68 for real citations vs 0.13 when the citation is moved to a random passage; 19 of 19 moved citations
caught; [serving][serving]). Personal-advice questions are refused by rules before any search.

**Serving.** A FastAPI service streams server-sent events: the papers first, then the answer as it is
written, then the checked answer. Exact repeats come from a cache keyed on every version (index, models,
prompt hash, providers). Providers fall back Groq → NVIDIA → Gemini with circuit breakers; with every key
invalid the service still returns the papers in 4.2 s ([serving][serving]). On the laptop, a new answer
shows its first text after 3,387 ms p50 and a cached one returns in 1.0 ms p50 ([serving][serving]). The
same pipeline runs behind a Gradio page for a free ZeroGPU host, where the reranker uses a lent GPU.

## 5. Evaluation method

- **Metrics.** Paper-level recall@k, nDCG@10 and MRR@10 over answerable questions; for answers, correctness
  against key facts (partial = 0.5), sentence-level faithfulness, citation precision and recall, abstention
  and refusal accuracy, and latency ([results intro][rows]).
- **Statistics.** 95% bootstrap intervals for every mean; paired bootstrap intervals and permutation p-values
  for every difference between two systems on the same questions.
- **Discipline.** Every setting (model, depth, fusion weight, query transformations) is chosen on dev; test
  is looked at once per decision. An ablation table adds one component per row ([final_v2][final2]).
- **Why pooling matters.** With the labels built for dense search only, dense retrieval scored recall@10
  0.910; with the labels after BM25 and hybrid were judged, the same system scored 0.822, and 0.769 after the
  later methods were judged ([R1, R2, R10][rows]). Nothing about dense search changed: the earlier labels
  simply did not know about relevant papers that only the newer methods found. Comparing a new method on the
  old labels would have punished it for those finds.
- **Pool as deep as the metric.** Labels pooled to depth 10 cannot support recall@20: under them only 78.7%
  of dense search's top 20 and 88.2% of the production system's had a label. Judging the rest (1,204 papers,
  105 of them relevant) lowered every row and shrank the production gain over dense from +0.043 to +0.035
  recall@20; the hybrid step's own gain (+0.025, p 0.006 → +0.014, p 0.173) stopped being significant
  ([final_v1][final], [final_v2][final2]).
- **The judge.** Nemotron 3 Ultra, a different family from the question writer (Gemini) and the answering
  model (gpt-oss). Against labels from a second, independent model on 50 answers: correctness kappa 0.841,
  faithfulness kappa 0.440 ([judge agreement][judge]). Correctness is trustworthy; faithfulness is lenient
  and is read as an upper bound.
- **Public benchmarks.** BEIR (nfcorpus, SciFact, TREC-COVID) for the retrievers and PubMedQA for the
  answering model ([BEIR][beir], [PubMedQA][pubmedqa]).
- **Continuous integration.** Every push rebuilds a small index of the papers judged for the dev questions
  and fails when retrieval or replayed answers drop below fixed thresholds (recall@10 0.6753, nDCG@10 0.8259).
  A deliberate break (rerank depth 10) gives recall@10 0.6518 and fails ([small CPU, fixture quality][cpu]).

## 6. Results

**Retrieval, test split** ([final_v2][final2]; 108 questions, 9,944 labels, every top-20 paper judged):

| System | nDCG@10 | Recall@10 | Recall@20 | Δ recall@20 vs dense |
|---|---|---|---|---|
| dense (bge-base) | 0.846 | 0.727 | 0.821 | — |
| + BM25, weighted hybrid | 0.850 | 0.727 | 0.835 | +0.014 [−0.005, +0.034], p 0.173 |
| + MedCPT rerank @30 | 0.859 | 0.750 | 0.856 | +0.035 [+0.008, +0.063], p 0.013 |

The nDCG@10 gain over dense (+0.013, p 0.160) is not significant: the top of the ranking barely moves. The
reliable gain is deeper, more relevant papers inside the top 20 that the answer step can use, and it only
becomes significant once the reranker is added; fusion alone is not significant on these labels.

**Answers, test split** ([R8, R9][rows]):

| Passages to the model | Answer correctness | Faithfulness | Citation P / R | Abstain acc. | Refusal acc. | Context recall |
|---|---|---|---|---|---|---|
| 6 (production) | 0.875 [0.824, 0.921] | 0.989 | 0.998 / 0.880 | 0.985 | 1.000 | 0.727 |
| 10 | 0.894 [0.852, 0.935] | 0.986 | 1.000 / 0.874 | 0.985 | 1.000 | 0.801 |

Ten passages raise context recall, but the correctness intervals overlap almost entirely, so production keeps
six: fewer tokens per answer on a free quota of 8,000 tokens a minute ([serving][serving]).

**Public benchmarks.** Dense nDCG@10: nfcorpus 0.374, SciFact 0.740, TREC-COVID 0.779, in line with the
published numbers for the model. Weighted hybrid: SciFact 0.768 (+0.027, p 0.003), nfcorpus and TREC-COVID
level with dense ([BEIR][beir]). PubMedQA (reasoning-required, 100 of 500 questions): 0.630 [0.530, 0.720]
([PubMedQA][pubmedqa]).

**Latency.** Laptop, per question: hybrid first stage 49.8 ms p50, MedCPT over 30 chunks 2,016 ms p50 on the
laptop GPU ([time per stage][stages]); on the CPU the reranker is 97% of retrieval time ([serving][serving]).
On 2-thread x86 CI runners, MedCPT float32 @30 takes 13,756 ms p50 and int8 @20 3,994 ms on the same CPU
([small CPU][cpu]).

**Reproducibility.** A fresh clone reaches a cited answer over 2,000 abstracts in 314 s with the README
commands ([reproducibility][repro]).

## 7. Error analysis

From the per-question files of the production configuration ([error analysis][errors]):

- **Retrieval by question type.** Recall@10: numeric 0.951, single fact 0.887, yes/no 0.754, synthesis 0.545
  (the best possible for synthesis is 0.682: those questions have 15.6 relevant papers per question and only
  10 fit in a top 10).
- **Answers.** 84 correct, 1 correct with one unsupported claim, 19 partially correct (a key fact left out;
  9 of them synthesis), 3 wrong, 1 wrong abstention, 1 answer to an unanswerable question.
- **The wrong answers.** One mixed two numbers from the same abstract (56.5% where the gold answer says 40%);
  two synthesis answers rested on other papers than the gold ones. The unanswerable question asked about
  "fluraxetine", an invented drug; the answer described fluoxetine.
- **Root cause of most misses.** Synthesis questions give the model 4–6 passages for 15.6 relevant
  papers per question: mean context recall 0.379 on those answers.

## 8. What did not work

| Idea | What happened | Evidence |
|---|---|---|
| General-purpose rerankers | bge-reranker-base @50 −0.039 nDCG@10 (p 0.004), MiniLM @50 −0.051 (p < 0.001) vs no reranking; only MedCPT, trained on PubMed searches, helped | [reranker choice][rerank-choice] |
| Query rewriting (abbreviations, LLM rewrite, HyDE) | nDCG@10 −0.001, −0.030, −0.033 vs hybrid on dev, none significant; one rewrite call took 57.5–114.6 s on the free tier | [query_dev][query-dev], [time per stage][stages] |
| Multi-query (several rewrites, fused) | helped recall@20 on dev (+0.042, p 0.021) but not on test after reranking (+0.002 nDCG@10, p 0.493; recall@20 +0.000) | [query_dev][query-dev], [final_v2][final2] |
| Moving reviews and trials up | nDCG@10 −0.029 (3 places, p 0.009) and −0.050 (5 places, p 0.000) on dev | [evidence_dev][evidence-dev] |
| Fine-tuned embedder (8 runs, 64,554 synthetic queries) | best run +0.006 nDCG@10 in the pipeline (p 0.166); TREC-COVID −0.0443 (p 0.005); more data made the dev score worse (5,000 rows +0.0121, all 64,554 −0.0098) | [fine-tuned embedder][ft-emb], [final_v2][final2] |
| Distilled reranker (MiniLM 22M–33M from MedCPT 110M) | training added +0.020 over the untrained student, but the best is −0.014 nDCG@10 (p 0.038) and −0.020 recall@20 (p 0.000) below MedCPT on test | [fine-tuned reranker][ft-rr], [final_v2][final2] |
| Semantic answer cache | near-miss questions ("adults over 75" vs "under 75") were closer (cosine up to 0.989) than true paraphrases (median 0.900): off by default | [serving][serving] |

The fine-tuning results have one likely explanation, visible in the learning curve: the models learned the
style of the synthetic queries rather than more medicine, so more synthetic data helped less. The base models
were already strong here; MedCPT in particular was trained on real PubMed searches.

## 9. Future work

1. **Synthesis questions** (the largest error class): detect broad questions and give them 10–15 short
   passages or a map-reduce answer over the top 20.
2. **Facts left out:** a prompt that asks for the key number of every cited finding, and a check that each
   cited passage is reflected in the answer.
3. **Numbers and names:** quote the sentence behind each number; check that every drug or gene named in the
   question appears in a cited passage before answering (would have caught "fluraxetine").
4. **Labels:** a person reviewing a sample of questions and labels, to put a human anchor under the
   model-made test set.
5. **Fine-tuning with real queries:** the synthetic-query result suggests the limit was the data, not the
   loss (BCE, MSE and ListNet within 0.003 of each other on dev, [fine-tuned reranker][ft-rr]).
6. **Scale:** an approximate index server and a GPU reranker with batching for corpora far beyond 300,000
   chunks.

## 10. Reproducing

Every row in [RESULTS.md](RESULTS.md) lists its command and commit. Quick start (2,000 abstracts, about five
minutes) and the full build are in the [README](../README.md). GPU steps (corpus embedding, query generation,
fine-tuning) run on free Kaggle notebooks driven by the scripts in `scripts/kaggle_*.py`.

[rows]: RESULTS.md#retrieval-and-answer-quality-own-question-set
[final]: RESULTS.md#final_v1-test-split-142-questions
[final2]: RESULTS.md#final_v2-test-split-142-questions
[query-dev]: RESULTS.md#query_dev-dev-split-94-questions
[evidence-dev]: RESULTS.md#evidence_dev-dev-split-94-questions
[stages]: RESULTS.md#time-per-stage-apple-m3-8-gb-measured-separately
[rerank-choice]: RESULTS.md#reranker-choice-dev-split
[errors]: RESULTS.md#error-analysis-test-split
[ft-emb]: RESULTS.md#fine-tuned-embedder-bge-base-en-v15
[ft-rr]: RESULTS.md#fine-tuned-reranker-cross-encoder
[cpu]: RESULTS.md#reranker-on-a-small-cpu-2-threads
[memory]: RESULTS.md#in-memory-index-no-qdrant-server
[serving]: RESULTS.md#serving-http-service-on-the-laptop
[repro]: RESULTS.md#reproducibility-fresh-clone-to-a-cited-answer
[trainset]: RESULTS.md#training-data-for-fine-tuning
[corpus]: RESULTS.md#corpus-build-apple-m3-8-gb-ram
[chunking]: RESULTS.md#chunking-264503-documents
[embedding]: RESULTS.md#embedding-speed
[dense]: RESULTS.md#dense-index-qdrant-1203-in-docker-299573-vectors--768
[latency]: RESULTS.md#search-latency-retriever-only
[beir]: RESULTS.md#public-benchmarks-retriever-only
[pubmedqa]: RESULTS.md#pubmedqa-answer-accuracy
[judge]: RESULTS.md#judge-agreement-with-hand-labels
