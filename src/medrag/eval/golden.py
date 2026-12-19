"""The golden question set and its relevance labels, stored as JSON Lines.

``golden_v1.jsonl`` - one question per line:

    {"id": "q0007", "question": "...", "gold_answer": "...", "key_facts": ["...", "..."],
     "qtype": "numeric", "difficulty": "medium", "expected": "answer", "source_pmids": [40571749],
     "split": "test", "smoke": false,
     "review": {"status": "approved", "note": "", "reviewed_at": "2026-12-18",
                "screen": "ok", "screen_note": ""},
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
ScreenVerdict = Literal["", "ok", "edit", "flag", "reject"]
"""First-pass check by a model before the human review. It never sets ``status``: only a person does."""
NEEDS_HUMAN: tuple[str, ...] = ("edit", "flag", "reject")

EXPECTED_FOR_TYPE: dict[str, str] = {
    "unanswerable": "abstain",
    "personal_advice": "refuse",
}


@dataclass
class Review:
    status: ReviewStatus = "unreviewed"
    """Set by a person only (``medrag eval review``)."""
    note: str = ""
    reviewed_at: str | None = None
    screen: ScreenVerdict = ""
    """Model screening verdict: ok (no change), edit (changed, original kept in ``origin``),
    flag (needs a human decision) or reject (proposed for removal; a person confirms)."""
    screen_note: str = ""
    second: Literal["", "approve", "edit", "reject"] = ""
    """Decision of a second, stronger model on questions the screening sent to review. A person's
    ``status`` always wins over it; a ``reject`` here drops the question unless a person approved it."""
    second_note: str = ""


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
        items = [i for i in items if not is_dropped(i)]
    return items


def is_dropped(item: GoldenItem) -> bool:
    """Rejected by a person, or by the second model with no person deciding otherwise."""
    if item.review.status == "rejected":
        return True
    return item.review.status == "unreviewed" and item.review.second == "reject"


def replace_item(item: GoldenItem, path: Path) -> None:
    """Save one question back into the file, re-reading it first so other changes are kept."""
    items = load_golden(path, include_rejected=True)
    items = [item if i.id == item.id else i for i in items]
    save_golden(items, path)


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


# --- dev / test split ---------------------------------------------------------------------------------


def _stable_hash(text: str, seed: int) -> int:
    import hashlib

    return int.from_bytes(hashlib.sha1(f"{seed}:{text}".encode()).digest()[:8], "big")


def assign_splits(items: list[GoldenItem], dev_share: float = 0.4, seed: int = 0) -> None:
    """Set ``item.split`` in place: about ``dev_share`` of each question type goes to dev.

    Questions that share a source paper always land in the same split (they are joined into groups
    first), so a paper seen while tuning on dev never decides a test question.
    """
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_with: dict[int, int] = {}
    for i, item in enumerate(items):
        for pmid in item.source_pmids:
            if pmid in first_with:
                parent[find(i)] = find(first_with[pmid])
            else:
                first_with[pmid] = i
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)
    by_type: dict[str, list[list[int]]] = defaultdict(list)
    for members in groups.values():
        by_type[items[min(members)].qtype].append(members)
    for type_groups in by_type.values():
        type_groups.sort(key=lambda g: _stable_hash(items[min(g)].question, seed))
        n_items = sum(len(g) for g in type_groups)
        dev_items = 0
        for members in type_groups:
            split = "dev" if dev_items < round(dev_share * n_items) else "test"
            if split == "dev":
                dev_items += len(members)
            for i in members:
                items[i].split = split  # type: ignore[assignment]


def pick_smoke(items: list[GoldenItem], per_type: int = 2, seed: int = 0) -> None:
    """Mark ``per_type`` dev questions of each type as the smoke subset (in place)."""
    for item in items:
        item.smoke = False
    for qtype in QTYPES:
        dev = [i for i in items if i.split == "dev" and i.qtype == qtype]
        dev.sort(key=lambda i: _stable_hash(i.id, seed))
        for item in dev[:per_type]:
            item.smoke = True


def apply_screen(items: list[GoldenItem], verdicts: Iterable[dict]) -> dict[str, int]:
    """Record model screening verdicts on the golden items, in place.

    Each verdict: ``{"id", "verdict": ok|edit|flag|reject, "note", and for edits the new
    "question" / "gold_answer" / "key_facts"}``. Edited fields keep their first value in ``origin``.
    The human review status is never touched. Returns counts per verdict.
    """
    by_id = {i.id: i for i in items}
    counts: dict[str, int] = defaultdict(int)
    for v in verdicts:
        item = by_id.get(v["id"])
        if item is None:
            raise ValueError(f"screening verdict for unknown question {v['id']!r}")
        verdict = v["verdict"]
        if verdict not in ("ok", *NEEDS_HUMAN):
            raise ValueError(f"{v['id']}: unknown screening verdict {verdict!r}")
        if verdict == "edit":
            changed = False
            for name in ("question", "gold_answer", "key_facts"):
                if name in v and v[name] != getattr(item, name):
                    original = getattr(item, name)
                    item.origin.setdefault(
                        f"original_{name}",
                        " | ".join(original) if isinstance(original, list) else original,
                    )
                    new = v[name]
                    if name == "key_facts" and (
                        not isinstance(new, list) or not all(isinstance(f, str) and f for f in new)
                    ):
                        raise ValueError(
                            f"{v['id']}: key_facts must be a list of non-empty strings"
                        )
                    setattr(item, name, new)
                    changed = True
            if not changed:
                verdict = "ok"
        item.review.screen = verdict
        item.review.screen_note = v.get("note", "")
        counts[verdict] += 1
    return dict(counts)


def apply_second(items: list[GoldenItem], decisions: Iterable[dict]) -> dict[str, int]:
    """Record a second model's final decisions (approve / edit / reject), in place.

    Questions a person has already reviewed are left alone (counted as ``skipped_human``).
    """
    by_id = {i.id: i for i in items}
    counts: dict[str, int] = defaultdict(int)
    for d in decisions:
        item = by_id.get(d["id"])
        if item is None:
            raise ValueError(f"second-review decision for unknown question {d['id']!r}")
        decision = d["decision"]
        if decision not in ("approve", "edit", "reject"):
            raise ValueError(f"{d['id']}: unknown decision {decision!r}")
        if item.review.status != "unreviewed":
            counts["skipped_human"] += 1
            continue
        if decision == "edit":
            changed = False
            for name in ("question", "gold_answer", "key_facts"):
                if name in d and d[name] != getattr(item, name):
                    new = d[name]
                    if name == "key_facts" and (
                        not isinstance(new, list) or not all(isinstance(f, str) and f for f in new)
                    ):
                        raise ValueError(
                            f"{d['id']}: key_facts must be a list of non-empty strings"
                        )
                    original = getattr(item, name)
                    item.origin.setdefault(
                        f"original_{name}",
                        " | ".join(original) if isinstance(original, list) else original,
                    )
                    setattr(item, name, new)
                    changed = True
            if not changed:
                decision = "approve"
        item.review.second = decision
        item.review.second_note = d.get("note", "")
        counts[decision] += 1
    return dict(counts)
