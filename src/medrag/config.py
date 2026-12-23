"""Typed settings.

Values come from four places. When the same value is set in more than one, the first one wins:

1. keyword arguments passed to ``load_settings`` (used by tests),
2. environment variables, prefixed ``MEDRAG_`` with ``__`` between nested names
   (``MEDRAG_LLM__PROVIDER=ollama`` sets ``settings.llm.provider``),
3. the ``.env`` file (same names as the environment variables, plus the provider API keys),
4. the YAML config file (``configs/default.yaml`` unless ``MEDRAG_CONFIG`` points elsewhere).

Anything not set anywhere falls back to the defaults below.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")

ProviderName = Literal["groq", "nvidia", "gemini", "openrouter", "ollama"]
ProviderKind = Literal["openai_compatible", "ollama"]


class ProviderSettings(BaseModel):
    """How to reach one language-model provider."""

    kind: ProviderKind = "openai_compatible"
    base_url: str
    model: str
    api_key_name: str | None = None
    """Which ``Settings`` field holds the key, for example ``groq_api_key``. None means no key."""
    requests_per_minute: float = Field(default=30.0, gt=0)
    tokens_per_minute: float | None = Field(default=None, gt=0)
    """Free tiers often cap tokens per minute as well as requests. None means no token cap."""
    timeout_s: float = Field(default=60.0, gt=0)
    keep_alive: str | None = None
    """Ollama only: how long the model stays in memory after a call ("5m", "0" = unload at once).
    Sent with every request, so it overrides a server-wide OLLAMA_KEEP_ALIVE. Not part of the cache key."""
    extra_body: dict[str, object] = Field(default_factory=dict)
    """Extra request fields sent as-is (for example ``think: false`` for Ollama). Part of the cache key."""


class CacheSettings(BaseModel):
    enabled: bool = True
    path: Path = Path(".llm_cache/llm.sqlite")


class RetrySettings(BaseModel):
    max_attempts: int = Field(default=5, ge=1)
    base_delay_s: float = Field(default=1.0, ge=0)
    max_delay_s: float = Field(default=30.0, ge=0)


def _default_providers() -> dict[str, ProviderSettings]:
    return {
        "groq": ProviderSettings(
            base_url="https://api.groq.com/openai/v1",
            model="openai/gpt-oss-120b",
            api_key_name="groq_api_key",
            requests_per_minute=30,
            tokens_per_minute=8000,
            extra_body={"reasoning_effort": "low"},
        ),
        "nvidia": ProviderSettings(
            base_url="https://integrate.api.nvidia.com/v1",
            model="nvidia/nemotron-3-ultra-550b-a55b",
            api_key_name="nvidia_api_key",
            requests_per_minute=30,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),
        "gemini": ProviderSettings(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-3.5-flash-lite",
            api_key_name="gemini_api_key",
            requests_per_minute=10,
        ),
        "openrouter": ProviderSettings(
            base_url="https://openrouter.ai/api/v1",
            model="google/gemma-4-31b-it:free",
            api_key_name="openrouter_api_key",
            requests_per_minute=20,
        ),
        "ollama": ProviderSettings(
            kind="ollama",
            base_url="http://localhost:11434",
            model="qwen3:4b-instruct",
            requests_per_minute=600,
            timeout_s=300,
            keep_alive="5m",
        ),
    }


class LLMSettings(BaseModel):
    provider: ProviderName = "groq"
    fallback: ProviderName | None = "nvidia"
    """Provider to try when the main one keeps failing after all retries. None turns this off."""
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=512, gt=0)
    providers: dict[str, ProviderSettings] = Field(default_factory=_default_providers)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)

    @field_validator("fallback", mode="before")
    @classmethod
    def _fallback_off(cls, value: object) -> object:
        """Let ``MEDRAG_LLM__FALLBACK=`` or ``=none`` / ``=null`` turn the fallback off from the shell."""
        if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
            return None
        return value

    @model_validator(mode="after")
    def _known_providers(self) -> LLMSettings:
        for name in (self.provider, self.fallback):
            if name is not None and name not in self.providers:
                raise ValueError(f"provider {name!r} has no entry under llm.providers")
        return self


def _default_ingest_files() -> list[str]:
    # Ten consecutive 2026-baseline files, newest first. Records here are mostly done being processed by
    # NLM (few "Publisher" records, MeSH present on about half), unlike the very newest files.
    return [f"pubmed26n{n:04d}.xml.gz" for n in range(1300, 1290, -1)]


class IngestSettings(BaseModel):
    """Where PubMed comes from and how the corpus is cleaned. Changing a value rebuilds the corpus."""

    base_url: str = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
    files: list[str] = Field(default_factory=_default_ingest_files)
    """Read in this order. Put newer files first: the first version of a PMID that we see is kept."""
    requests_per_minute: float = Field(default=30, gt=0)
    min_words: int = Field(default=30, ge=0)
    min_english_ratio: float = Field(default=0.05, ge=0, le=1)
    drop_truncated: bool = True
    near_duplicate_threshold: float = Field(default=0.8, gt=0, le=1)
    shard_rows: int = Field(default=50_000, gt=0)


QuantizationKind = Literal["none", "scalar", "binary"]


class IndexSettings(BaseModel):
    """Chunking, embedding and the vector store. Chunk or model changes need a re-embed and re-index."""

    max_tokens: int = Field(default=512, gt=16)
    """The embedding model's window, special tokens included. Longer documents are split."""
    overlap_sentences: int = Field(default=1, ge=0)
    chunk_shard_rows: int = Field(default=25_000, gt=0)
    chunks_dir: Path = Path("data/chunks")
    vectors_dir: Path = Path("data/vectors")
    embed_model: str = "BAAI/bge-base-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    """Added to queries only (never to passages), as the model card asks."""
    embed_batch_size: int = Field(default=32, gt=0)
    device: str | None = None
    """Device for bulk embedding: cpu, mps or cuda. None picks the best one available."""
    query_device: str = "cpu"
    """Device for embedding one search query. On the M3 the CPU was as fast as MPS (p50 19.4 vs 20.9 ms)
    and has no warm-up."""
    qdrant_url: str = "http://localhost:6333"
    collection: str = "medrag_chunks"
    hnsw_m: int = Field(default=16, gt=1)
    hnsw_ef_construct: int = Field(default=100, gt=0)
    search_ef: int = Field(default=128, gt=0)
    quantization: QuantizationKind = "scalar"
    oversampling: float = Field(default=2.0, ge=1)
    rescore: bool = True


class SparseSettings(BaseModel):
    """BM25 keyword search. Changing ``variant`` needs ``medrag bm25-index``; ``k1`` and ``b`` do not."""

    index_dir: Path = Path("data/bm25")
    """One sub-folder per tokenizer variant."""
    variant: Literal["plain", "stem", "bio_nostem", "bio"] = "bio_nostem"
    k1: float = Field(default=1.2, ge=0)
    b: float = Field(default=0.75, ge=0, le=1)


class HybridSettings(BaseModel):
    method: Literal["rrf", "weighted"] = "weighted"
    dense_depth: int = Field(default=100, gt=0)
    sparse_depth: int = Field(default=100, gt=0)
    rrf_c: float = Field(default=60.0, gt=0)
    alpha: float = Field(default=0.6, ge=0, le=1)


class RerankSettings(BaseModel):
    """Cross-encoder reranking of the first stage's top ``depth`` chunks (off unless ``enabled``)."""

    enabled: bool = False
    model: str = "ncbi/MedCPT-Cross-Encoder"
    depth: int = Field(default=30, gt=0)
    """How many first-stage candidates the reranker reads."""
    device: str | None = None
    batch_size: int = Field(default=16, gt=0)
    max_length: int = Field(default=512, gt=0)
    quantize: bool = False
    """Dynamic int8 quantisation of the cross-encoder's linear layers, on CPU only (for a small CPU host)."""
    score_cache: Path | None = None
    """Evaluation only: a folder of scores computed earlier for this model (see ``CachedScoreReranker``)."""
    score_cache_golden: Path = Path("eval/golden/golden_v1.jsonl")


class QuerySettings(BaseModel):
    """Changes to the question before the first-stage search (the reranker still reads the original)."""

    abbreviations: bool = False
    abbreviations_path: Path = Path("data/abbrev/abbreviations.json")
    llm: Literal["none", "rewrite", "hyde", "multi"] = "none"
    llm_provider: str = "nvidia_qwen"
    """An entry under ``llm.providers``; not the answer model, and not the judge's model family."""


class MetadataSettings(BaseModel):
    """Filters read from the question, and evidence-aware ordering."""

    filters: Literal["off", "hard", "soft"] = "off"
    boost: int = Field(default=5, ge=0)
    """Soft filters: matching chunks move up this many places."""
    evidence_boost: int = Field(default=0, ge=0)
    """Systematic reviews, meta-analyses and randomized trials move up this many places (0 = off)."""
    depth: int = Field(default=50, gt=0)


class RetrievalSettings(BaseModel):
    """Which search the answer pipeline uses: ``dense``, ``bm25`` or ``hybrid`` (both, fused)."""

    kind: Literal["dense", "bm25", "hybrid"] = "dense"
    sparse: SparseSettings = Field(default_factory=SparseSettings)
    hybrid: HybridSettings = Field(default_factory=HybridSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    query: QuerySettings = Field(default_factory=QuerySettings)
    metadata: MetadataSettings = Field(default_factory=MetadataSettings)


PassageOrder = Literal["score", "edges"]


class RAGSettings(BaseModel):
    """Answering: how much retrieved text the model sees, which prompt, and generation settings."""

    retrieve_k: int = Field(default=20, gt=0)
    """Chunks fetched from the index. More than ``max_passages``, because chunks of one paper are merged."""
    max_passages: int = Field(default=6, gt=0)
    """Papers (passages) given to the model at most."""
    context_tokens: int = Field(default=2500, gt=0)
    """Budget for the passage text in the prompt (estimated tokens, about 4 characters each)."""
    order: PassageOrder = "score"
    """``score``: best passage first. ``edges``: best passages at the start and end, weakest in the middle."""
    prompt: str = "answer_v1"
    """Prompt template id: a file ``<id>.yaml`` in ``medrag/rag/prompts/``."""
    temperature: float = Field(default=0.0, ge=0)
    max_tokens: int = Field(default=1024, gt=0)
    """Reply limit. Reasoning models spend part of it thinking, so it is larger than the answer needs."""
    min_score: float | None = Field(default=0.60, ge=-1, le=1)
    """A best retrieval score below this abstains without calling the model. None: off. A low floor for
    clearly off-topic questions only; it depends on the embedding model, so re-check it when that changes."""
    trace_path: Path | None = Path("artifacts/traces/rag.jsonl")
    """One JSON line per question answered. None: no trace."""


class ServeSettings(BaseModel):
    """The HTTP service (``medrag serve``)."""

    providers: list[str] = Field(default_factory=lambda: ["groq", "nvidia", "gemini"])
    """Language models tried in order for each answer; a provider whose key is missing is left out."""
    max_llm_wait_s: float = Field(default=5.0, ge=0)
    """A provider whose own rate limiter would wait longer than this goes behind the others."""
    llm_attempts: int = Field(default=2, ge=1)
    """Tries per provider before moving to the next (the batch tools use ``llm.retry``)."""
    breaker_failures: int = Field(default=3, ge=1)
    breaker_reset_s: float = Field(default=60.0, gt=0)
    rate_per_minute: float = Field(default=10.0, gt=0)
    """Answers per client per minute (protects the free-tier language-model quota)."""
    rate_burst: int = Field(default=5, ge=1)
    answer_cache_items: int = Field(default=2048, ge=0)
    answer_cache_ttl_s: float = Field(default=86400.0, gt=0)
    query_vector_cache_items: int = Field(default=4096, ge=0)
    semantic_cache_threshold: float | None = Field(default=None, ge=0, le=1)
    """Serve the answer of an earlier question this similar (cosine). None: off (the default)."""
    llm_disk_cache: bool = True
    """Reuse replies from the language-model client's disk cache (shared with the evaluation tools).
    Off for load tests, so they measure real model calls."""
    retrieval_slots: int = Field(default=1, ge=1)
    """Retrievals (embed + search + rerank) running at once. More than the CPU cores can feed makes every
    request slower; on the 8 GB laptop two at once already collapsed (see the load test)."""
    queue_timeout_s: float = Field(default=20.0, gt=0)
    """Longest wait for a retrieval slot before answering 503 "busy"."""
    token_timeout_s: float = Field(default=60.0, gt=0)
    """Longest wait for the next piece of the answer."""
    start_wait_s: float = Field(default=0.0, ge=0)
    """At start-up, keep retrying for this long while the index files or the vector store are not ready yet
    (on a host that fetches the index as it starts). 0: fail at once."""
    daily_answer_cap: int | None = Field(default=None, ge=0)
    """Most new (not cached) language-model answers per UTC day, for a public demo on free quotas. After
    that, questions get the papers without a written answer. None: no cap."""
    feedback_path: Path = Path("artifacts/feedback/feedback.jsonl")
    cors_origins: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEDRAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = "INFO"
    log_json: bool = False
    data_dir: Path = Path("data")
    llm: LLMSettings = Field(default_factory=LLMSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    index: IndexSettings = Field(default_factory=IndexSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    serve: ServeSettings = Field(default_factory=ServeSettings)

    # Secrets keep their usual names (no MEDRAG_ prefix) so they match each provider's docs.
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY", "groq_api_key")
    )
    nvidia_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("NVIDIA_API_KEY", "nvidia_api_key")
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "gemini_api_key")
    )
    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENROUTER_API_KEY", "openrouter_api_key")
    )
    hf_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("HF_TOKEN", "hf_token")
    )

    def api_key_for(self, provider: str) -> str | None:
        """The API key for ``provider``, or None when it needs none or none is set."""
        field = self.llm.providers[provider].api_key_name
        if field is None:
            return None
        secret = getattr(self, field, None)
        return secret.get_secret_value() if secret else None


def load_settings(
    config_path: str | Path | None = None,
    env_file: str | Path | None = ".env",
    **overrides: object,
) -> Settings:
    """Build ``Settings`` from overrides, environment, ``.env`` and the YAML file.

    A missing YAML file is not an error: the code defaults are complete on their own.
    """
    yaml_path = Path(config_path or os.environ.get("MEDRAG_CONFIG", DEFAULT_CONFIG_PATH))

    class _Settings(Settings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                dotenv_settings,
                YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path),
            )

    return _Settings(_env_file=env_file, **overrides)  # type: ignore[call-arg,arg-type]
