"""Read the model's reply: its status (answered, not enough evidence, personal advice) and its citations.

The model cites passages by number, ``[2]`` or ``[1][3]`` or ``[1, 3]`` or ``[1-3]``. Each number must
be one of the passages it was given. A number outside that range, or a PMID that was not in the
passages, means the model invented a source: the reply fails validation and the failure is logged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from medrag.rag.context import Passage

Status = Literal["answered", "insufficient_evidence", "personal_advice", "refused_scope", "error"]

INSUFFICIENT_MARKER = "INSUFFICIENT_EVIDENCE"
PERSONAL_MARKER = "PERSONAL_ADVICE"

# [3]  [1, 3]  [1;3]  [1-3], also with an en or em dash   (not "[a]" or "[...]")
_DASHES = "\u2013\u2014-"  # en dash, em dash, hyphen (last, so it is not read as a range)
_BRACKET = re.compile(rf"\[\s*(\d+(?:\s*[,;{_DASHES}]\s*\d+)*)\s*\]")
# gpt-oss models were trained to cite web results as 【1】 or 【1†L5-L9】; read those as [1].
_LENTICULAR = re.compile(r"\u3010\s*(\d+)(?:\u2020[^\u3011]*)?\s*\u3011")
_PMID = re.compile(r"\bPMID:?\s*(\d{5,9})\b", re.IGNORECASE)
_MAX_RANGE = 20  # "[1-500]" is not a real citation; treat the ends as two numbers


def normalise_citations(text: str) -> str:
    """Rewrite other citation styles the models use into ``[n]``: ``【1】【2】`` -> ``[1][2]``."""
    return _LENTICULAR.sub(r"[\1]", text)


def citation_numbers(text: str) -> list[int]:
    """Every passage number cited in ``text``, in order of first appearance, ranges expanded."""
    seen: dict[int, None] = {}
    for match in _BRACKET.finditer(text):
        for part in re.split(r"\s*[,;]\s*", match.group(1)):
            ends = [int(x) for x in re.split(rf"\s*[{_DASHES}]\s*", part)]
            numbers: Sequence[int]
            if len(ends) == 2 and 0 <= ends[1] - ends[0] <= _MAX_RANGE:
                numbers = range(ends[0], ends[1] + 1)
            else:
                numbers = ends
            for n in numbers:
                seen.setdefault(n, None)
    return list(seen)


@dataclass
class Citation:
    number: int
    pmid: int
    title: str
    journal: str
    year: int | None
    url: str
    chunk_ids: list[str]


@dataclass
class CitationCheck:
    citations: list[Citation] = field(default_factory=list)
    """Valid citations, in order of first appearance in the answer."""
    invalid_numbers: list[int] = field(default_factory=list)
    """Cited numbers with no matching passage (an invented source)."""
    unknown_pmids: list[int] = field(default_factory=list)
    """PMIDs written in the answer that were not among the passages."""
    uncited_answer: bool = False
    """An answer was given but it cites nothing, so none of it can be checked."""

    @property
    def ok(self) -> bool:
        return not (self.invalid_numbers or self.unknown_pmids or self.uncited_answer)

    @property
    def issues(self) -> list[str]:
        out = []
        if self.invalid_numbers:
            out.append(f"cites passages that do not exist: {self.invalid_numbers}")
        if self.unknown_pmids:
            out.append(f"mentions PMIDs that were not provided: {self.unknown_pmids}")
        if self.uncited_answer:
            out.append("answer has no citations")
        return out


def check_citations(answer: str, passages: list[Passage], status: Status) -> CitationCheck:
    by_number = {p.number: p for p in passages}
    check = CitationCheck()
    for n in citation_numbers(answer):
        p = by_number.get(n)
        if p is None:
            check.invalid_numbers.append(n)
            continue
        check.citations.append(
            Citation(n, p.pmid, p.title, p.journal, p.year, p.url, list(p.chunk_ids))
        )
    provided = {p.pmid for p in passages}
    check.unknown_pmids = sorted({int(m) for m in _PMID.findall(answer)} - provided)
    check.uncited_answer = (
        status == "answered" and not check.citations and not check.invalid_numbers
    )
    return check


@dataclass
class ParsedReply:
    status: Status
    answer: str
    """The answer text (markers removed). For an abstention, the model's reason, if it gave one."""
    format_error: str | None = None
    """Set when the reply did not follow the requested format (for example broken JSON)."""


def _from_text(raw: str) -> ParsedReply:
    text = normalise_citations(raw).strip()
    head = text.lstrip("*_` ").upper()
    if head.startswith(PERSONAL_MARKER):
        return ParsedReply("personal_advice", "")
    if head.startswith(INSUFFICIENT_MARKER):
        reason = text.lstrip("*_` ")[len(INSUFFICIENT_MARKER) :].lstrip(" :*_-").strip()
        return ParsedReply("insufficient_evidence", reason)
    if INSUFFICIENT_MARKER in text.upper():
        # The marker after some text: the model hedged. Keep the text, but treat it as an abstention so
        # a half-answer is never shown as a confident one.
        return ParsedReply("insufficient_evidence", text)
    if not text:
        return ParsedReply("error", "", format_error="empty reply")
    return ParsedReply("answered", text)


def _from_json(raw: str) -> ParsedReply:
    text = raw.strip()
    if text.startswith("```"):  # a fenced block: ```json ... ```
        text = text.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(text)
        status = str(data["status"]).strip().lower()
        answer = normalise_citations(str(data.get("answer") or "")).strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        reply = _from_text(raw)
        reply.format_error = f"reply is not the requested JSON: {type(exc).__name__}"
        return reply
    if status not in ("answered", "insufficient_evidence", "personal_advice"):
        return ParsedReply("error", answer, format_error=f"unknown status {status!r}")
    return ParsedReply(status, answer)  # type: ignore[arg-type]


def parse_reply(raw: str, output: Literal["text", "json"]) -> ParsedReply:
    return _from_json(raw) if output == "json" else _from_text(raw)
