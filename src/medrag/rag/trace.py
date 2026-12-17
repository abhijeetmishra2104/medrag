"""Append-only JSONL trace: one line per question answered.

A trace line holds what is needed to explain and replay a run: the question, the settings, the
retrieved chunk ids and scores, the passages given to the model, the prompt id and hash, the raw
reply, the parsed status and citations, the validation result, per-stage timings and token counts.
Passage text is not copied (it is in the index under its chunk id), which keeps lines small.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class TraceWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def read_traces(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
