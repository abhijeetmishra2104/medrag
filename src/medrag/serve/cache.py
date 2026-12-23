"""In-memory caches for the service: exact answers, query vectors, and an optional semantic answer cache.

Every key includes the **version** of everything that shapes an answer (index collection, embedding model,
reranker, prompt hash, language model). A new model or index gives new keys, so stale entries are never
served; they simply age out. Entries also expire after ``ttl_s``.

The semantic cache (answer of a *similar* earlier question) is off by default: in a medical setting a
near-duplicate question ("statins in people over 75" vs "statins in people under 75") can need a different
answer, so it is only used with a very high similarity threshold.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def normalise_question(q: str) -> str:
    """Lower case, single spaces, no trailing punctuation: "What is X? " and "what is x" match."""
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip(" ?!.")


def cache_key(question: str, version: str) -> str:
    return hashlib.sha256(f"{version}\n{normalise_question(question)}".encode()).hexdigest()


class TTLCache:
    """A thread-safe least-recently-used cache whose entries expire after ``ttl_s`` seconds."""

    def __init__(self, max_items: int = 1024, ttl_s: float = 3600.0, clock=time.monotonic) -> None:
        self.max_items, self.ttl_s, self.clock = max_items, ttl_s, clock
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._data.get(key)
            if item is None or self.clock() - item[0] > self.ttl_s:
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (self.clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class CachedQueryEncoder:
    """Wraps an encoder's ``encode_queries`` with an LRU cache of query vectors (passages are not cached)."""

    def __init__(self, encoder: Any, max_items: int = 4096) -> None:
        self.inner = encoder
        self.cache = TTLCache(max_items, ttl_s=float("inf"))

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        out: list[np.ndarray | None] = [self.cache.get(q) for q in queries]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            vecs = self.inner.encode_queries([queries[i] for i in missing], batch_size)
            for i, v in zip(missing, vecs, strict=True):
                self.cache.put(queries[i], v)
                out[i] = v
        return np.stack(out)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def wrap_query_encoders(
    retriever: Any, max_items: int = 4096, _seen: set[int] | None = None
) -> int:
    """Put a :class:`CachedQueryEncoder` around every dense encoder inside a (wrapped) retriever."""
    seen = _seen if _seen is not None else set()
    if id(retriever) in seen or not hasattr(retriever, "__dict__"):
        return 0
    seen.add(id(retriever))
    n = 0
    for name, value in list(vars(retriever).items()):
        if name == "encoder" and hasattr(value, "encode_queries"):
            if not isinstance(value, CachedQueryEncoder):
                setattr(retriever, name, CachedQueryEncoder(value, max_items))
                n += 1
        elif hasattr(value, "search") or hasattr(value, "encoder"):
            n += wrap_query_encoders(value, max_items, seen)
    return n


class SemanticCache:
    """Answers of earlier questions, found by question-vector similarity (cosine >= ``threshold``)."""

    def __init__(
        self, encode: Callable[[list[str]], np.ndarray], threshold: float, max_items: int = 1024
    ) -> None:
        self.encode, self.threshold, self.max_items = encode, threshold, max_items
        self._vecs: list[np.ndarray] = []
        self._items: list[tuple[str, Any]] = []
        self._lock = threading.Lock()

    def get(self, question: str, version: str) -> tuple[Any, float] | None:
        with self._lock:
            if not self._vecs:
                return None
            v = self.encode([question])[0]
            sims = np.stack(self._vecs) @ v
            for i in np.argsort(-sims):
                if sims[i] < self.threshold:
                    return None
                if self._items[i][0] == version:
                    return self._items[i][1], float(sims[i])
            return None

    def put(self, question: str, version: str, value: Any) -> None:
        v = self.encode([question])[0]
        with self._lock:
            self._vecs.append(v)
            self._items.append((version, value))
            if len(self._vecs) > self.max_items:
                self._vecs.pop(0)
                self._items.pop(0)
