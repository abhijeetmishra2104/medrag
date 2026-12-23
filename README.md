# MedRAG

[![CI](https://github.com/abhijeetmishra2104/medrag/actions/workflows/ci.yml/badge.svg)](https://github.com/abhijeetmishra2104/medrag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Ask a research question; get a short answer from 264,503 PubMed abstracts (96.6% from 2025) in which every
claim cites a paper, or a plain "the papers do not answer this". Built and measured on an 8 GB laptop and
free tiers, at zero cost.

- **Retrieval:** keyword + dense search and a PubMed-trained reranker find 86% of the relevant papers in the
  top 20 on held-out questions; dense search alone finds 82% (p 0.013).
- **Answers:** correctness 0.875 on 142 held-out questions; 25 of 26 unanswerable questions declined; 8 of 8
  personal-advice questions refused. Code checks that every `[n]` points to a paper the model was given.
- **Negative results kept:** fine-tuning my own embedder and reranker, query rewriting and HyDE were built,
  measured and left out because they did not help on held-out questions.
- **How it was measured:** 236 questions drafted by one model from sampled abstracts; relevance judged by a
  model from another family; questions screened by two models. No person labelled them (see
  [Limitations](#limitations)).

> **Research answers, not medical advice.** MedRAG summarises published research. It does not diagnose,
> treat or give personal medical advice. Talk to a qualified clinician about your own health.

A real answer (laptop CPU, the small CI index of 4,965 chunks; a question from the dev set):

> **Q:** Does synchronous telehealth administration of the Alberta Infant Motor Scale show strong agreement
> with face-to-face evaluations for assessing infant gross motor development?
>
> **A:** Yes. A prospective cross-sectional study of 123 infants found that the Alberta Infant Motor Scale
> administered via synchronous telehealth had an overall intraclass correlation coefficient of 0.99 with
> face-to-face administration, indicating excellent agreement, especially for older infants [1].
> *1 cited paper, every citation checked.*
>
> [1] Synchronous telehealth and face-to-face administration of the Alberta Infant Motor Scale.
> *Developmental Medicine and Child Neurology*, 2026. [PMID 40576266](https://pubmed.ncbi.nlm.nih.gov/40576266/)

**Demo:** not online yet. The free Hugging Face Space (`deploy/zerogpu/`) is built and tested locally and
deploys with one command once a Hugging Face token is set ([how](#public-demo-hugging-face-space)). To run
the same page on your machine: `MEDRAG_INDEX__QDRANT_URL=memory uv run --extra serve --with gradio python
deploy/zerogpu/app.py` (needs the index built as in [Quick start](#quick-start-a-small-working-system)).

## Results

Held-out test split of the project's own question set (142 questions: 108 answerable, 26 unanswerable, 8
personal advice; the 108 carry the retrieval metrics). Every setting was chosen on a separate dev split first;
these numbers are the single test look. Before any comparison, the judge model graded every paper any method
put in a top 20 (9,944 relevance labels), so no method is marked wrong for finding papers that earlier methods
missed. (Labels pooled only to depth 10 had overstated the gain below; see final_v2's notes.) Values with 95%
bootstrap intervals and paired permutation p-values are in [docs/RESULTS.md](docs/RESULTS.md).

**Retrieval** ([Ablation summary, final_v2](docs/RESULTS.md#final_v2-test-split-142-questions)):

| System | nDCG@10 | Recall@10 | Recall@20 | Recall@20 vs dense |
|---|---|---|---|---|
| Dense search (`bge-base-en-v1.5`) | 0.846 | 0.727 | 0.821 | — |
| + BM25, weighted hybrid | 0.850 | 0.727 | 0.835 | +0.014 (p 0.173) |
| + MedCPT cross-encoder over the top 30 (**production**) | **0.859** | **0.750** | **0.856** | **+0.035 (p 0.013)** |

**Answers** (production pipeline: hybrid + MedCPT, six papers to `openai/gpt-oss-120b`, an open-weight model
served free by Groq; row R8 in [docs/RESULTS.md](docs/RESULTS.md#retrieval-and-answer-quality-own-question-set);
graded by Nemotron 3 Ultra, NVIDIA's model, a different family from the question writer and the answerer; a
partly correct answer scores 0.5):

| Answer correctness | Faithfulness* | Citation precision / recall* | Abstained correctly | Refused correctly |
|---|---|---|---|---|
| 0.875 [0.824, 0.921] | 0.989 | 0.998 / 0.880 | 25 of 26 unanswerable | 8 of 8 personal-advice |

\* Upper bounds. The judge agrees with a second, independent model on correctness (Cohen's kappa 0.84) but
only weakly on faithfulness (kappa 0.44). Speed on the laptop service: first answer text after 3.4 s (median),
most of it the reranker; repeated questions come from the cache in 1 ms
([Serving](docs/RESULTS.md#serving-http-service-on-the-laptop)).
Public checks: the dense retriever reproduces published BEIR scores (nDCG@10 nfcorpus 0.374, SciFact 0.740,
TREC-COVID 0.779); on PubMedQA, a reading test where the model sees an abstract without its conclusion, the
answering model scores 0.630 on 100 questions.

## How it works

![Architecture: offline corpus and index build, online answer pipeline, evaluation and CI](docs/architecture.svg)

(Drawn by [docs/architecture.py](docs/architecture.py).)

1. **Corpus.** Ten PubMed baseline files, checksum-verified, cleaned and de-duplicated into 264,503 English
   abstracts ([data card](docs/DATA_CARD.md)). One year of literature on purpose: the answering model's
   knowledge ends before it, so answers must come from retrieval.
2. **Indexes.** Abstracts are split into 299,573 chunks of at most 512 tokens and embedded with
   `bge-base-en-v1.5` on a free Kaggle GPU (40 minutes). Dense vectors live in Qdrant (int8 HNSW), or in
   memory with exact search on hosts without a Qdrant server. A BM25 index uses biomedical tokens.
3. **Search.** Dense and BM25 run in parallel; their scores are fused (weight 0.6 on dense, top 100 from
   each). MedCPT, a cross-encoder trained on PubMed searches, re-orders the top 30 chunks.
4. **Answer.** Chunks of the same paper merge; the best six papers go to the model with numbered labels.
   Code checks that every `[n]` points to a paper the model was given, and flags a cited sentence when fewer
   than 40% of its content words appear in its cited passages (a word-overlap check, not a proof of support).
   Providers fall back Groq → NVIDIA → Gemini; if all fail, the papers are still returned.
5. **Serve.** FastAPI with server-sent events (papers first, then the answer as it is written, then the
   checked citations), caching, rate limits, a daily answer cap and prompt-injection guards; or the same
   pipeline behind a Gradio page for the free demo host.
6. **Measure.** A question set of 236 questions in six types (dev 94, test 142), pooled relevance labels, a
   judge from a different model family, paired statistics, and a CI gate that fails a pull request when
   retrieval or answers get worse.

## What did not help

Built, measured, and left out (details in [docs/RESULTS.md](docs/RESULTS.md)):

| Tried | Result | Where measured |
|---|---|---|
| General rerankers (MS MARCO MiniLM, bge-reranker-base) | made rankings worse than no reranking; only the PubMed-trained MedCPT helped | dev |
| Query rewriting by a language model, HyDE, abbreviation expansion, multi-query | nDCG@10 −0.030, −0.033, −0.001 on dev (none significant); multi-query +0.002 on test (p 0.493) for an extra model call per question | dev, test |
| Moving reviews and trials up the ranking | nDCG@10 −0.050 (p < 0.001) | dev |
| Fine-tuning the embedder on 64,554 synthetic queries (8 runs) | +0.006 nDCG@10 in the pipeline (p 0.166), −0.044 on TREC-COVID (p 0.005): kept the base model ([model card](docs/MODEL_CARD_EMBEDDER.md)) | test, BEIR |
| Distilling MedCPT (110M parameters) into MiniLM rerankers (22M–33M; 4 runs) | −0.014 nDCG@10 vs MedCPT (p 0.038): kept MedCPT ([model card](docs/MODEL_CARD_RERANKER.md)) | test |

The fine-tuning data (67,984 synthetic queries with screened hard negatives) is described in
[docs/TRAINING_DATA_CARD.md](docs/TRAINING_DATA_CARD.md); the full write-up is
[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by `uv` automatically.

```bash
make install            # create .venv and install everything
cp .env.example .env    # then add a free API key (see the file)
uv run medrag doctor    # check the machine and the configuration
make test lint          # unit tests (no network) and lint
```

## Quick start: a small working system

From a fresh clone to a cited answer over 2,000 abstracts, with Docker running and a free Groq key in `.env`:

```bash
make install && cp .env.example .env    # add GROQ_API_KEY
make qdrant-up
uv run medrag ingest --limit 2000       # download one PubMed baseline file, keep 2,000 abstracts
uv run medrag chunk
uv run medrag embed                     # about 2.5 minutes on an Apple M3
uv run medrag index
uv run medrag bm25-index
uv run medrag ask "What are recent findings on physical activity and depression in older adults?"
```

Measured on a fresh clone (Apple M3, 8 GB, uv and model caches already filled): 314 s in total, of which
ingest 64 s, embedding 2,228 chunks 158 s, the answer 15 s. The full corpus needs a GPU for embedding (about
40 minutes on a free Kaggle T4, `scripts/kaggle_embed.py`).

## Language-model client

All language-model calls go through one `LLMClient`. The provider is chosen in `configs/default.yaml`
or with the `MEDRAG_LLM__PROVIDER` environment variable.

```bash
uv run medrag llm "Say hello"                        # default hosted provider
MEDRAG_LLM__PROVIDER=ollama uv run medrag llm "Say hello"   # local model through Ollama
```

Responses are cached on disk, so the same request twice makes only one network call.

## Corpus

The corpus is 264,503 English PubMed abstracts, mostly from 2025, built from the U.S. National Library of
Medicine's PubMed baseline files. The data is not stored in this repo; one command re-creates it:

```bash
uv run medrag ingest                  # download, clean, deduplicate -> data/corpus/*.parquet + manifest.json
uv run medrag ingest --limit 20000    # a small corpus for quick experiments
uv run python scripts/corpus_stats.py # statistics as Markdown tables
```

Re-running with the same settings changes nothing. Sources, licence terms, filtering rules, counts and
known biases are in [docs/DATA_CARD.md](docs/DATA_CARD.md). Source: U.S. National Library of Medicine, PubMed.

## Search and answer

Chunks of the corpus are embedded with `BAAI/bge-base-en-v1.5` and stored in Qdrant (Docker).

```bash
make qdrant-up                                     # start Qdrant
uv run medrag search "metformin colorectal cancer" --k 5
uv run medrag ask "Does metformin use lower the risk of colorectal cancer?"
uv run medrag ask "..." --show-context --json      # every passage given to the model; the full trace record
```

`medrag ask` retrieves 20 chunks, merges chunks of the same paper, gives the model up to six numbered papers
and asks it to cite them as `[n]`. Every citation is checked against the papers that were given. When the
papers do not answer the question it says so instead of guessing, and personal medical questions ("should I
stop my statin?") get a fixed reply that points to a health professional. Prompts are versioned files in
`src/medrag/rag/prompts/`; each run is logged as one JSON line in `artifacts/traces/rag.jsonl`.

## HTTP service and demo page

```bash
uv sync --extra serve
make qdrant-up
uv run medrag serve --port 8000                    # demo page at http://localhost:8000
docker compose up --build                          # or: API + Qdrant in Docker (CPU-only image)
```

| Endpoint | What it does |
|---|---|
| `POST /ask` | `{"question": "..."}` → server-sent events: `meta`, `sources` (numbered papers), `token` (answer pieces), `done` (checked answer, citations, timings). `"stream": false` returns one JSON object. |
| `POST /search` | `{"question": "...", "k": 10}` → ranked chunks, no language model. |
| `GET /healthz` | `starting` while models and index load (HTTP 503), then vector store reachable, state of each language-model provider, versions (index, embedder, reranker, prompt, models, commit). |
| `GET /metrics` | Prometheus metrics: requests, stage latency, cache hits, provider failures, guardrail actions. |
| `POST /feedback` | `{"run_id": "...", "rating": "up" \| "down"}`, appended to `artifacts/feedback/feedback.jsonl`. |

How it behaves:

- **Streaming.** Sources are sent before the model starts; answer text follows as it is generated.
- **Caching.** Exact repeats (after lower-casing and trimming) are served from memory. The cache key includes
  the index, both models, the prompt hash and the provider list, so changing any of them never serves an old
  answer. A semantic cache exists but is off: near-identical questions can need different answers.
- **Fallbacks.** Providers are tried in order (Groq, NVIDIA, Gemini). A provider that keeps failing is skipped
  for a minute (circuit breaker); one whose free token budget is used up moves behind the others. If every
  provider fails, the papers are still returned, with a message that no answer could be written.
- **Guardrails.** Personal medical questions and attempts to override the instructions are refused; sentences
  inside retrieved abstracts that look like instructions are removed before the prompt is built; every
  citation is validated and weakly supported sentences are flagged. Every answer carries a "research only,
  not medical advice" notice.
- **Limits.** Per client: 10 answers a minute (HTTP 429 after that). Per server: one retrieval at a time,
  queued for up to 20 s (HTTP 503 after that). Optional daily cap on new answers (`serve.daily_answer_cap`):
  after it, questions get the papers and a message instead of an answer. All settings are under `serve:` in
  the config (`MEDRAG_SERVE__...` environment variables).
- **Start-up.** The port opens at once; models and index load in the background and the page shows "waking
  up" until they are ready. With `serve.start_wait_s` the service also waits for index files and the vector
  store that are still arriving.

Load test and profiler: `scripts/load_test.py`, `scripts/profile_retrieval.py`. Results are in
`docs/RESULTS.md`.

### Public demo (Hugging Face Space)

Free Hugging Face accounts can host Gradio Spaces on ZeroGPU (a GPU lent for each call); creating a Docker or
CPU Gradio Space needs a paid plan (Hugging Face's Spaces docs, December 2026). So the demo has two forms:

- `deploy/zerogpu/` (default, free): a Gradio page over the same service code. The index is held in memory
  (`index.qdrant_url: memory`, exact search; on the test split it gives the same scores as Qdrant, see
  `docs/RESULTS.md`, "In-memory index") and MedCPT reranks the top 30 on the lent GPU.
- `deploy/space/`: a Docker Space with Qdrant and the HTTP service in one container on a 2-core CPU. There the
  demo reranks the top 20 with MedCPT quantised to int8 instead of the top 30 in full precision: on 2-thread
  x86 runners that cut the reranker from 13.8 s to 4.0 s per question (p50) on one CPU and from 15.3 s to 7.1 s
  on an older one, at a cost of about 0.01 nDCG@10 on the CI fixture (`docs/RESULTS.md`, "Reranker on a small
  CPU").

```bash
uv run --with gradio_client python scripts/deploy_space.py all    # needs HF_TOKEN (write) and provider keys in .env
uv run python scripts/deploy_space.py all --kind docker           # the Docker form
```

`index` uploads the index files to a private dataset, `space` uploads the committed app and sets secrets and
variables (API keys are Space secrets, never files), `wait` times a cold start and one question. The page
footer shows the commit, index, models and prompt version that are running. Local run of the Gradio form:
`MEDRAG_INDEX__QDRANT_URL=memory uv run --extra serve --with gradio python deploy/zerogpu/app.py`.

## Continuous integration

Every push and pull request runs (`.github/workflows/ci.yml`):

- **Checks:** ruff (lint and format), mypy, the unit tests (offline, no models).
- **Evaluation gate** (`medrag eval gate`): a small index of the papers judged for the dev questions
  (4,077 PMIDs in `eval/ci/fixture_pmids.txt`; the abstracts are fetched from NCBI E-utilities at run time and
  indexed with the same code as the full system). It scores retrieval on the 70 answerable dev questions,
  before and after the reranker, and replays recorded model replies for the dev smoke questions to check
  outcomes and citations, so it needs no API keys. It fails if any metric drops below `eval/ci/thresholds.json`.
- **Secret scan:** gitleaks over the full history.

A manual workflow (`full-eval.yml`) runs the full evaluation against a live index with API keys from the
repository secrets.

## Running cost

Zero. Nothing in this project needs a payment card. Each free tier it uses, and the limits that matter:

| Service | Used for | Limits that matter (as observed or published, December 2026) |
|---|---|---|
| Groq (free plan) | main answer model, `openai/gpt-oss-120b` | response headers say 100 requests/day for this model (the docs say more); 8,000 tokens/min |
| NVIDIA API catalog (free developer access) | evaluation judge; second answer model | no published limits; HTTP 429 when calls come faster than about 30/min |
| Google AI Studio (free tier) | third answer model, `gemini-3.5-flash-lite` | per-minute limits not public; free-tier prompts may be used by Google; frequent 503s |
| NCBI (PubMed baseline FTP and E-utilities) | the corpus; the CI fixture | the client keeps to one request every 2 s |
| Kaggle notebooks | corpus embedding, query generation, fine-tuning | 30 GPU hours/week (`kaggle quota`) |
| GitHub Actions | CI and the evaluation gate | free on public repositories (standard runners) |
| Hugging Face Hub | models, private dataset with the index | free storage for the files here |
| Hugging Face Spaces (ZeroGPU) | the public demo | free accounts: up to 2 ZeroGPU Spaces; GPU time per visitor per day (2 min signed out, 5 min signed in) |

To stay inside these on a public demo: per-client rate limit, questions of 3–1,000 characters, at most 300 new
answers per UTC day (`serve.daily_answer_cap`; after that the demo still lists the papers), answers cached,
and Groq → NVIDIA → Gemini fallback with a clear "try again in a minute" message when all are rate-limited.

## Evaluation

Every change is scored on the same test questions before it is kept. Results go to `docs/RESULTS.md`.

```bash
uv run medrag eval --config baseline_dense            # golden set, test split: run folder + a results row
uv run medrag eval --config baseline_dense --smoke    # 2 questions of each type (a few minutes)
uv run medrag eval --config baseline_dense --split dev --no-generate   # retrieval metrics only, no model calls
uv run medrag eval compare RUN_A RUN_B                # paired test: is B really better than A?
uv run medrag eval beir nfcorpus scifact              # public retrieval benchmarks (BEIR)
uv run medrag eval pubmedqa                           # yes/no/maybe accuracy of the answering model
uv run medrag eval review                             # review golden questions by hand
uv run medrag eval label && uv run medrag eval agreement   # hand-label answers; judge-vs-human agreement
```

- **Golden set** (`eval/golden/`): research questions over the corpus, drafted by a writer model from randomly
  sampled abstracts and checked by two other models (not by a person; each run report says how each question
  was checked). Types: single fact, yes/no, numeric, multi-paper synthesis,
  unanswerable (the system should say the papers do not answer), and personal advice (it should refuse).
  Split into dev (for tuning) and test (for reported numbers).
- **Relevance labels**: the top papers of several searches are pooled and graded 0/1/2 by a judge model, so a
  system is not marked wrong for finding a different paper that answers the question.
- **Metrics**: recall@k, nDCG@10 and MRR@10 at the paper level; faithfulness and citation precision/recall
  sentence by sentence; answer correctness against key facts; abstention and refusal accuracy; latency. Each
  with a 95% bootstrap interval. Definitions and hand-worked unit tests are in `src/medrag/eval/metrics.py`
  and `tests/test_eval_metrics.py`.
- **Judge**: a different model family from both the question writer and the answering model, with versioned
  prompts in `src/medrag/eval/prompts/`, checked against labels from a second, independent model.
- A run folder (`artifacts/eval/runs/...`) holds the configuration, one JSON line per question, the metrics
  and a report with a breakdown by question type and the worst 20 questions.

## Repository map

| Path | What is there |
|---|---|
| `src/medrag/ingest/` | PubMed download, XML parsing, cleaning, filters, de-duplication |
| `src/medrag/index/` | chunking, embedding, Qdrant and in-memory stores, BM25, hybrid fusion |
| `src/medrag/rerank/`, `src/medrag/query/` | cross-encoder reranking; query rewriting and filters (measured, off) |
| `src/medrag/rag/` | the answer pipeline, versioned prompts, citation and support checks, guardrails |
| `src/medrag/llm/` | one client for every model call: cache, retries, rate limits, provider fallback |
| `src/medrag/eval/` | golden set, pooled labels, judge, metrics, statistics, ablations, the CI gate |
| `src/medrag/trainset/`, `src/medrag/finetune/` | synthetic training data; embedder and reranker fine-tuning |
| `src/medrag/serve/` | FastAPI service, demo page, Gradio demo helpers |
| `configs/` | default settings and one file per evaluated configuration |
| `eval/` | golden questions, relevance labels, CI fixture and thresholds |
| `scripts/`, `notebooks/` | Kaggle GPU jobs, benchmarks, deployment, one-off analyses |
| `deploy/` | the two demo hosting forms (ZeroGPU Gradio Space, Docker Space) |
| `docs/` | results, technical report, data / training-data / model cards, the architecture diagram |
| `tests/` | 436 unit tests (no network) |

## Limitations

- **The question set was written and checked by models.** 236 questions drafted by Gemini from sampled
  abstracts, relevance judged by Nemotron, reviewed by two models; one question was reviewed by a person.
  The judge agrees with a second model on correctness (kappa 0.84) but only weakly on faithfulness (0.44).
  Absolute scores may be optimistic; differences between systems use the same labels and are more reliable.
- **Broad questions are the weak spot.** Synthesis questions have a median of 15.6 relevant papers but the
  answer sees 4–6: recall@10 0.545 and context recall 0.379 (see Error analysis in `docs/RESULTS.md`).
- **One year of abstracts, English only, no full text.** Answers reflect what 2025 abstracts report, not the
  whole literature, and cannot see methods or results that only appear in full papers.
- **Free tiers set the speed and volume.** Groq allowed 100 requests a day for the main model; NVIDIA and
  Gemini publish no limits. The reranker takes about 3 s per question on a laptop CPU (1.3 s on its GPU).
- **The demo is not deployed yet**, and its host (ZeroGPU) has not been tested on the platform itself.
- **Exact in-memory search** is fine for 300,000 chunks; a much larger corpus needs an approximate index
  server again.

## Licence and data

- **Code:** MIT ([LICENSE](LICENSE)).
- **Data:** the corpus is built from the PubMed baseline under NLM's terms. **Source: U.S. National Library
  of Medicine, PubMed.** MedRAG is not affiliated with or endorsed by NLM. Some abstracts are copyrighted by
  their publishers or authors, so this repository ships the code that rebuilds the corpus, not the data
  ([data card](docs/DATA_CARD.md)).
- **Models:** `BAAI/bge-base-en-v1.5` (MIT) and `ncbi/MedCPT-Cross-Encoder` (listed as "other" with an NCBI/NLM
  research disclaimer; read its terms before reuse). The fine-tuned models and the synthetic training set
  are not published: they were not adopted, and the training set contains abstract text.
- **Medical disclaimer:** research summaries only, not medical advice; see the notice at the top.
