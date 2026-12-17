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
