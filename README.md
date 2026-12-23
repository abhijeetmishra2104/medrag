# MedRAG

Question answering over PubMed research abstracts. You ask a research question; the system finds relevant
papers and a language model writes an answer that cites them.

> **Research answers, not medical advice.** MedRAG summarises published research. It does not diagnose,
> treat or give personal medical advice. Talk to a qualified clinician about your own health.

Work in progress. Today the repo holds the project scaffold (configuration, a command-line tool, a
provider-agnostic language-model client with a disk cache), the corpus pipeline, a dense vector index and a
baseline answer pipeline with checked citations, and an evaluation harness that scores retrieval and answers.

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
  sampled abstracts and reviewed by hand. Types: single fact, yes/no, numeric, multi-paper synthesis,
  unanswerable (the system should say the papers do not answer), and personal advice (it should refuse).
  Split into dev (for tuning) and test (for reported numbers).
- **Relevance labels**: the top papers of several searches are pooled and graded 0/1/2 by a judge model, so a
  system is not marked wrong for finding a different paper that answers the question.
- **Metrics**: recall@k, nDCG@10 and MRR@10 at the paper level; faithfulness and citation precision/recall
  sentence by sentence; answer correctness against key facts; abstention and refusal accuracy; latency. Each
  with a 95% bootstrap interval. Definitions and hand-worked unit tests are in `src/medrag/eval/metrics.py`
  and `tests/test_eval_metrics.py`.
- **Judge**: a different model family from both the question writer and the answering model, with versioned
  prompts in `src/medrag/eval/prompts/`, checked against hand labels.
- A run folder (`artifacts/eval/runs/...`) holds the configuration, one JSON line per question, the metrics
  and a report with a breakdown by question type and the worst 20 questions.
