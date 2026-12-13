# MedRAG

Question answering over PubMed research abstracts. You ask a research question; the system finds relevant
papers and a language model writes an answer that cites them.

> **Research answers, not medical advice.** MedRAG summarises published research. It does not diagnose,
> treat or give personal medical advice. Talk to a qualified clinician about your own health.

Work in progress. Today the repo holds the project scaffold (configuration, a command-line tool, a
provider-agnostic language-model client with a disk cache) and the corpus pipeline. Retrieval and evaluation
come next.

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
