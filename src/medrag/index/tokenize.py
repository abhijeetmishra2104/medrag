# ruff: noqa: RUF001, RUF002, RUF003  (Greek letters are the point of this file)
"""Turning text into search terms for keyword (BM25) search.

Four variants, so their effect can be measured:

- ``plain``: lowercase words of two or more letters/digits, English stop words removed (the usual default).
- ``stem``: ``plain`` + Snowball English stemming ("infections" and "infection" both become "infect").
- ``bio_nostem``: biomedical rules (below), no stemming.
- ``bio``: biomedical rules + stemming of plain words (words with digits are never stemmed).

Biomedical rules, each because plain word splitting breaks a common kind of medical term:

1. Greek letters become their names: "TNF-α" and "TNF-alpha" give the same terms; "μg" becomes "ug".
2. Hyphenated and slashed terms keep their parts; hyphenated ones that look like a gene, protein or virus
   name (a part is short or holds a digit) also get a joined form: "IL-6" → "il", "6", "il6", so it
   matches "IL6".
   "SARS-CoV-2" → "sars", "cov", "2", "sarscov2". "anti-inflammatory" → "anti", "inflammatori" (no join).
3. Decimal numbers stay whole: "0.5" is one term, not "0" and "5".
4. A number glued to a unit is split: "5mg" → "5", "mg", so it matches "5 mg"; "5mg/kg" → "5", "mg", "kg".
5. Single digits are kept (the "6" of IL-6 matters); single letters are dropped.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from typing import Literal

Variant = Literal["plain", "stem", "bio_nostem", "bio"]
VARIANTS: tuple[str, ...] = ("plain", "stem", "bio_nostem", "bio")

# A common English stop-word list (the one scikit-learn and bm25s use), trimmed of words that carry meaning
# in medicine: "no", "not", "nor" (negation), "less", "more", "few", "most", "same" and "against".
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again all am an and any are aren as at be because been before being below
    between both but by can cannot could couldn did didn do does doesn doing don down during each
    for from further had hadn has hasn have haven having he her here hers herself him himself his
    how i if in into is isn it its itself just ll me mightn mustn my myself needn now o of off on
    once only or other our ours ourselves out over own re s shan she should shouldn so some such t
    than that the their theirs them themselves then there these they this those through to too under
    until up ve very was wasn we were weren what when where which while who whom why will with won
    would wouldn y you your yours yourself yourselves also however thus therefore within among via
    whether may might must shall et al
    """.split()  # noqa: SIM905
)

GREEK: dict[str, str] = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta",
    "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "ο": "omicron",
    "π": "pi", "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "χ": "chi",
    "ψ": "psi", "ω": "omega",
}  # fmt: skip

_PLAIN = re.compile(r"(?u)\b\w\w+\b")
_MICRO_UNIT = re.compile(r"μ(?=(?:g|l|m|mol|s|v|a|w|kat|iu)\b)")
_GREEK = re.compile("|".join(GREEK))
_TERM = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
_DECIMAL = re.compile(r"^\d+\.\d+$")
_NUMBER_UNIT = re.compile(r"^(\d+(?:\.\d+)?)([a-z]+)$")
_SPLIT = re.compile(r"[-./]")


@lru_cache(maxsize=1)
def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("english")


def normalise(text: str) -> str:
    """Unicode compatibility form, lowercase, micro sign before a unit → "u", other Greek letters → names."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _MICRO_UNIT.sub("u", text)
    # No spaces are added: "α-synuclein" keeps its hyphen and so splits like any compound.
    return _GREEK.sub(lambda m: GREEK[m.group(0)], text)


def _split_unit(tok: str) -> list[str]:
    m = _NUMBER_UNIT.match(tok)
    return list(m.groups()) if m else [tok]


def _bio_terms(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TERM.findall(normalise(text)):
        if _DECIMAL.match(tok):
            out.append(tok)
            continue
        if any(c in tok for c in "-./"):
            parts = [p for p in _SPLIT.split(tok) if p]
            for p in parts:
                out.extend(_split_unit(p))
            # Join only real hyphen compounds that look like names ("il-6"), not ratios ("mg/kg").
            if (
                len(parts) > 1
                and "/" not in tok
                and "." not in tok
                and any(len(p) <= 3 or any(c.isdigit() for c in p) for p in parts)
            ):
                out.append("".join(parts))
            continue
        out.extend(_split_unit(tok))
    return [t for t in out if (len(t) > 1 or t.isdigit()) and t not in STOPWORDS]


def _stem(terms: list[str]) -> list[str]:
    """Stem plain words only: "il6", "0.5" and "covid19" are left as they are."""
    idx = [i for i, t in enumerate(terms) if t.isalpha()]
    if idx:
        stemmed = _stemmer().stemWords([terms[i] for i in idx])
        for i, s in zip(idx, stemmed, strict=True):
            terms[i] = s
    return terms


def tokenize(text: str, variant: Variant = "bio") -> list[str]:
    """The search terms of one text, in order (repeats kept: BM25 counts them)."""
    if variant in ("plain", "stem"):
        terms = [t for t in _PLAIN.findall(text.lower()) if t not in STOPWORDS]
        return _stem(terms) if variant == "stem" else terms
    if variant in ("bio", "bio_nostem"):
        terms = _bio_terms(text)
        return _stem(terms) if variant == "bio" else terms
    raise ValueError(f"unknown tokenizer variant {variant!r}; choose from {VARIANTS}")


def tokenize_many(texts: Iterable[str], variant: Variant = "bio") -> list[list[str]]:
    return [tokenize(t, variant) for t in texts]
