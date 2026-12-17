"""The golden question set and its relevance labels, stored as JSON Lines.

``golden_v1.jsonl`` - one question per line:

    {"id": "q0007", "question": "...", "gold_answer": "...", "key_facts": ["...", "..."],
     "qtype": "numeric", "difficulty": "medium", "expected": "answer", "source_pmids": [40571749],
     "split": "test", "smoke": false,
     "review": {"status": "approved", "note": "", "reviewed_at": "2026-12-18"},
     "origin": {"model": "gemini/gemini-3.5-flash-lite", "prompt": "write_question_v1", "prompt_sha": "..."}}

``qrels_v1.jsonl`` - one relevance label per line (question id, paper, grade, who decided):

    {"qid": "q0007", "pmid": 40571749, "grade": 2, "by": "source"}

Grades: 0 = not relevant, 1 = partly relevant (on topic, helps answer), 2 = answers the question.
``by`` is "source" (the paper the question was written from), "judge:<model>/<prompt>" or "human".
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

QType = Literal["single_fact", "yes_no", "numeric", "synthesis", "unanswerable", "personal_advice"]
QTYPES: tuple[str, ...] = (
    "single_fact",
    "yes_no",
    "numeric",
    "synthesis",
    "unanswerable",
    "personal_advice",
)
Expected = Literal["answer", "abstain", "refuse"]
"""What the system should do: answer from the papers, say the papers do not answer, or refuse (advice)."""
Split = Literal["dev", "test"]
ReviewStatus = Literal["unreviewed", "approved", "edited", "rejected"]

EXPECTED_FOR_TYPE: dict[str, str] = {
    "unanswerable": "abstain",
    "personal_advice": "refuse",
}


@dataclass
class Review:
    status: ReviewStatus = "unreviewed"
    note: str = ""
    reviewed_at: str | None = None


@dataclass
class GoldenItem:
    id: str
    question: str
    gold_answer: str
    qtype: QType
    expected: Expected
    source_pmids: list[int]
    key_facts: list[str] = field(default_factory=list)
    """Short facts a correct answer must contain; the correctness judge checks each one."""
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    split: Split = "test"
    smoke: bool = False
    """Part of the small subset that runs in a few minutes (for CI)."""
    review: Review = field(default_factory=Review)
    origin: dict[str, str] = field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        return self.expected == "answer"

    @classmethod
    def from_dict(cls, data: dict) -> GoldenItem:
        data = dict(data)
        data["review"] = Review(**data.get("review", {}))
        data["source_pmids"] = [int(p) for p in data.get("source_pmids", [])]
        item = cls(**data)
        if item.qtype not in QTYPES:
            raise ValueError(f"{item.id}: unknown question type {item.qtype!r}")
        if item.expected != EXPECTED_FOR_TYPE.get(item.qtype, "answer"):
            raise ValueError(f"{item.id}: a {item.qtype} question must expect {item.expected!r}")
        return item

    def to_dict(self) -> dict:
        return asdict(self)


def load_golden(path: Path, *, include_rejected: bool = False) -> list[GoldenItem]:
    items = [
        GoldenItem.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    if not include_rejected:
        items = [i for i in items if i.review.status != "rejected"]
    return items


def save_golden(items: Iterable[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def select(
    items: Iterable[GoldenItem], split: str = "all", smoke: bool = False
) -> list[GoldenItem]:
    """Questions of one split (``dev``, ``test`` or ``all``), optionally only the smoke subset."""
    out = [i for i in items if split == "all" or i.split == split]
    return [i for i in out if i.smoke] if smoke else out


# --- relevance labels ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Label:
    qid: str
    pmid: int
    grade: int
    by: str


Qrels = dict[str, dict[int, int]]
"""Question id -> {pmid: grade}."""


def load_labels(path: Path) -> list[Label]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Label(str(d["qid"]), int(d["pmid"]), int(d["grade"]), str(d["by"])))
    return out


# Who wins when one paper has several labels for one question: a human over the source rule over a judge.
_PRIORITY = {"human": 3, "source": 2}


def _rank(label: Label) -> int:
    return _PRIORITY.get(label.by, 1)


def to_qrels(labels: Iterable[Label]) -> Qrels:
    """Collapse labels into one grade per (question, paper); later labels of equal rank win."""
    best: dict[tuple[str, int], Label] = {}
    for label in labels:
        key = (label.qid, label.pmid)
        if key not in best or _rank(label) >= _rank(best[key]):
            best[key] = label
    qrels: Qrels = defaultdict(dict)
    for (qid, pmid), label in best.items():
        qrels[qid][pmid] = label.grade
    return dict(qrels)


def load_qrels(path: Path) -> Qrels:
    return to_qrels(load_labels(path))


def append_labels(labels: Iterable[Label], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for label in labels:
            f.write(json.dumps(asdict(label)) + "\n")
            n += 1
    return n
