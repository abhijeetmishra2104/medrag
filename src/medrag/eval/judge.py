"""The LLM judge: relevance grades, faithfulness with citation support, and answer correctness.

The judge is a different model family from both the question writer and the answering model, so no
model grades its own words. Every call goes through ``LLMClient`` (disk cache, temperature 0): the same
answer is judged the same way every time, and re-running an evaluation costs no new calls. Prompts are
versioned files; every verdict records the judge model and prompt id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from medrag.eval.draft import parse_json
from medrag.eval.metrics import SentenceJudgement
from medrag.eval.templates import EvalPrompt, load_eval_prompt
from medrag.llm.base import LLMError
from medrag.logs import get_logger
from medrag.rag.citations import citation_numbers

log = get_logger(__name__)

# Sentence ends: . ! or ? (optionally followed by citation markers), then space and a capital letter,
# digit or bracket. Decimal points ("0.62") and "e.g. x" do not match because no space+capital follows.
_SENTENCE_END = re.compile(r"(?<=[.!?])((?:\s*\[[\d,;\s\u2013\u2014-]+\])*)\s+(?=[A-Z0-9(\[])")
_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|vs|approx|Fig|No|Dr)\.$", re.IGNORECASE)

_LEVELS = ("full", "partial", "none")


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping citation markers with the sentence they follow."""
    text = " ".join(text.split())
    if not text:
        return []
    out: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        piece = text[start : m.start()]
        if _ABBREV.search(piece):
            continue
        out.append((piece + m.group(1)).strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def _level(value: object) -> str:
    v = str(value).strip().lower()
    return v if v in _LEVELS else "none"


@dataclass
class Verdict:
    """One judge decision plus what it cost and where it came from."""

    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    judge: str = ""
    prompt: str = ""


class Judge:
    def __init__(self, llm: Any, *, max_tokens: int = 2048, use_cache: bool = True) -> None:
        self.llm = llm
        self.max_tokens = max_tokens
        self.use_cache = use_cache
        self.calls = 0

    @property
    def name(self) -> str:
        return str(self.llm.name)

    def _ask(self, prompt: EvalPrompt, **fields: object) -> Verdict:
        self.calls += 1
        tag: dict[str, Any] = {"judge": self.name, "prompt": f"{prompt.id}@{prompt.sha}"}
        try:
            reply = self.llm.generate(
                prompt.render(**fields),
                use_cache=self.use_cache,
                temperature=0.0,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            return Verdict(True, parse_json(reply.text), **tag)
        except (LLMError, ValueError) as exc:
            log.warning("judge.failed", extra={"fields": {"prompt": prompt.id, "error": str(exc)}})
            return Verdict(False, error=str(exc), **tag)

    # --- relevance -----------------------------------------------------------------------------------

    def grade_relevance(self, question: str, docs: list[tuple[int, str, str]]) -> dict[int, int]:
        """Grade (pmid, title, abstract) documents 0/1/2 for the question. Missing grades are left out."""
        prompt = load_eval_prompt("judge_relevance_v1")
        block = "\n\n".join(
            f"Abstract {i} (PMID {pmid})\nTitle: {title}\n{_trim(text)}"
            for i, (pmid, title, text) in enumerate(docs, start=1)
        )
        verdict = self._ask(prompt, question=question, documents=block)
        if not verdict.ok:
            return {}
        wanted = {pmid for pmid, _, _ in docs}
        out: dict[int, int] = {}
        for entry in verdict.data.get("grades", []):
            try:
                pmid, grade = int(entry["pmid"]), int(entry["grade"])
            except (KeyError, TypeError, ValueError):
                continue
            if pmid in wanted and grade in (0, 1, 2):
                out[pmid] = grade
        return out

    # --- faithfulness and citations ------------------------------------------------------------------

    def judge_faithfulness(
        self, question: str, answer: str, passages: str
    ) -> tuple[list[SentenceJudgement], Verdict]:
        """Per-sentence support verdicts for the claim sentences of an answer."""
        prompt = load_eval_prompt("judge_faithfulness_v1")
        sentences = split_sentences(answer)
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1))
        verdict = self._ask(prompt, question=question, passages=passages, sentences=numbered)
        if not verdict.ok:
            return [], verdict
        by_n = {}
        for entry in verdict.data.get("sentences", []):
            try:
                by_n[int(entry["n"])] = entry
            except (KeyError, TypeError, ValueError):
                continue
        out: list[SentenceJudgement] = []
        for i, sentence in enumerate(sentences, start=1):
            entry = by_n.get(i)
            if entry is None:
                verdict.ok = False
                verdict.error = f"judge skipped sentence {i}"
                return [], verdict
            if not entry.get("claim", True):
                continue
            cited = citation_numbers(sentence)
            bad = [int(n) for n in entry.get("irrelevant_citations", []) if str(n).isdigit()]
            out.append(
                SentenceJudgement(
                    supported=_level(entry.get("supported")),
                    cited=cited,
                    cited_support=_level(entry.get("cited_support")) if cited else "none",
                    irrelevant_citations=[n for n in bad if n in cited],
                )
            )
        return out, verdict

    # --- correctness ---------------------------------------------------------------------------------

    def judge_correctness(
        self, question: str, gold_answer: str, key_facts: list[str], answer: str
    ) -> Verdict:
        prompt = load_eval_prompt("judge_correctness_v1")
        facts = "\n".join(f"- {f}" for f in key_facts) or "- (none given: use the gold answer)"
        verdict = self._ask(
            prompt, question=question, gold_answer=gold_answer, key_facts=facts, answer=answer
        )
        if verdict.ok and verdict.data.get("verdict") not in ("correct", "partial", "incorrect"):
            verdict.ok = False
            verdict.error = f"unknown verdict {verdict.data.get('verdict')!r}"
        return verdict


def _trim(text: str, limit: int = 2500) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."
