# MedRAG

Question answering over PubMed research abstracts. You ask a research question; the system finds relevant
papers and a language model writes an answer that cites them.

> **Research answers, not medical advice.** MedRAG summarises published research. It does not diagnose,
> treat or give personal medical advice. Talk to a qualified clinician about your own health.

Work in progress. Today the repo holds the project scaffold: configuration, a command-line tool and a
provider-agnostic language-model client with a disk cache. Data, retrieval and evaluation come next.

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
