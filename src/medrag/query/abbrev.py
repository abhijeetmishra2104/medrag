"""Abbreviations: learn "long form (SHORT)" pairs from the corpus, then add the other form to a query.

Learning follows Schwartz & Hearst (2003): in "insulin-like growth factor-binding protein (IGFBP)", the short
form is inside the brackets, and the long form is the words just before it whose letters can spell it (each
short-form character matched from right to left, the first one at the start of a word). Pairs seen in at least
``min_count`` abstracts are kept, with the most common long form for each short form.

Expansion adds, never replaces: "IGFBP genes" → "IGFBP genes insulin-like growth factor-binding protein", and
"insulin-like growth factor-binding protein" → "... IGFBP". BM25 then matches papers that use either form;
dense search barely changes because the meaning is the same.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

_PAREN = re.compile(r"\(([^()]{2,12})\)")
_SHORT_OK = re.compile(r"^[A-Za-z][A-Za-z0-9\-]*$")


def _best_long_form(short: str, before: str) -> str | None:
    """Schwartz-Hearst: the shortest run of words before the brackets that spells ``short``."""
    words = before.split()
    max_words = min(len(short) + 5, len(short) * 2)
    words = words[-max_words:]
    candidate = " ".join(words)
    s, j = len(short) - 1, len(candidate) - 1
    sf, lf = short.lower(), candidate.lower()
    while s >= 0:
        c = sf[s]
        if not c.isalnum():
            s -= 1
            continue
        while j >= 0 and (lf[j] != c or (s == 0 and j > 0 and lf[j - 1].isalnum())):
            j -= 1
        if j < 0:
            return None
        s -= 1
        j -= 1
    start = lf.rfind(" ", 0, j + 1) + 1
    long_form = candidate[start:].strip(" ,;:")
    if len(long_form) <= len(short) or long_form.lower().startswith(short.lower()):
        return None
    return long_form


def find_pairs(text: str) -> list[tuple[str, str]]:
    out = []
    for m in _PAREN.finditer(text):
        short = m.group(1).strip()
        if not _SHORT_OK.match(short) or not any(ch.isupper() for ch in short):
            continue
        dot = text.rfind(". ", 0, m.start())
        sentence_start = dot + 2 if dot >= 0 else 0
        long_form = _best_long_form(short, text[sentence_start : m.start()])
        if long_form and len(long_form.split()) <= len(short) + 5:
            out.append((short, long_form))
    return out


def learn(texts: Iterable[str], min_count: int = 3) -> dict[str, str]:
    """Short form → most common long form, kept when the pair appears in ≥ ``min_count`` texts."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for text in texts:
        for short, long_form in set(find_pairs(text)):
            # "sodium-glucose cotransporter-2" and "sodium-glucose cotransporter 2" are one long form
            counts[short][re.sub(r"[\s\-]+", " ", long_form.lower())] += 1
    out = {}
    for short, c in counts.items():
        long_form, n = c.most_common(1)[0]
        if n >= min_count and n >= 0.5 * sum(c.values()):  # one clear meaning only
            out[short] = long_form
    return out


class Abbreviations:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.short_to_long = mapping
        self.long_to_short = {v: k for k, v in mapping.items()}
        self._short_re = (
            re.compile(
                r"\b(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")\b"
            )
            if mapping
            else None
        )

    @classmethod
    def load(cls, path: Path) -> Abbreviations:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def expand(self, query: str) -> str:
        extra: list[str] = []
        if self._short_re is not None:
            for short in dict.fromkeys(self._short_re.findall(query)):
                extra.append(self.short_to_long[short])
        low = re.sub(r"[\s\-]+", " ", query.lower())
        for long_form, short in self.long_to_short.items():
            if len(long_form) > 8 and long_form in low and short not in query:
                extra.append(short)
        extra = [e for e in dict.fromkeys(extra) if e.lower() not in low]
        return f"{query} {' '.join(extra)}" if extra else query


def corpus_texts(corpus_dir: Path) -> Iterable[str]:
    """Title + abstract of every paper, one parquet file at a time."""
    import pyarrow.parquet as pq

    for f in sorted(corpus_dir.glob("part-*.parquet")):
        t = pq.read_table(f, columns=["title", "abstract"])
        for title, abstract in zip(t["title"].to_pylist(), t["abstract"].to_pylist(), strict=True):
            yield f"{title or ''}. {abstract or ''}"


def build(corpus_dir: Path, out: Path, min_count: int = 3) -> dict[str, str]:
    mapping = learn(corpus_texts(corpus_dir), min_count)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(dict(sorted(mapping.items())), indent=0, ensure_ascii=False), encoding="utf-8"
    )
    return mapping
