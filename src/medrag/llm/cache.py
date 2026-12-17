"""Disk cache for language-model calls.

The key is a SHA-256 hash of everything that can change the reply: provider, model, the messages, the
generation parameters and any extra request fields. Two calls with the same key get the same stored reply,
so re-running an experiment costs no API quota and gives the same text.

Storage is one SQLite file: one row per call, safe across threads and processes, easy to inspect with the
``sqlite3`` tool, and one file to delete when the cache must be cleared.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medrag.llm.base import LLMResponse, Message

CACHE_FORMAT_VERSION = 1
"""Bump this when the key recipe or stored format changes, so old rows stop matching."""


def cache_key(
    provider: str,
    model: str,
    messages: list[Message],
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> str:
    """Stable hash of a request. Dict order and ``None`` parameters do not change it."""
    payload = {
        "v": CACHE_FORMAT_VERSION,
        "provider": provider,
        "model": model,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "params": {k: v for k, v in params.items() if v is not None},
        "extra": extra or {},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class LLMCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stats = CacheStats()
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS llm_cache (
                   key TEXT PRIMARY KEY,
                   provider TEXT NOT NULL,
                   model TEXT NOT NULL,
                   request TEXT NOT NULL,
                   response TEXT NOT NULL,
                   created_at REAL NOT NULL)"""
        )
        self._db.commit()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            row = self._db.execute(
                "SELECT response FROM llm_cache WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                self.stats.misses += 1
                return None
            self.stats.hits += 1
        data = json.loads(row[0])
        return LLMResponse(
            text=data["text"],
            provider=data["provider"],
            model=data["model"],
            usage=data.get("usage", {}),
            cached=True,
            finish_reason=data.get("finish_reason"),
        )

    def put(self, key: str, request: dict[str, Any], response: LLMResponse) -> None:
        stored = {
            "text": response.text,
            "provider": response.provider,
            "model": response.model,
            "usage": response.usage,
            "finish_reason": response.finish_reason,
        }
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key,
                    response.provider,
                    response.model,
                    json.dumps(request, ensure_ascii=False),
                    json.dumps(stored, ensure_ascii=False),
                    time.time(),
                ),
            )
            self._db.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()
