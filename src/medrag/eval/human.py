"""Human checks: review of the golden questions, hand labels for answers, and judge-vs-human agreement.

Hand labels live in ``eval/human/answer_labels_v1.jsonl``, one per (question, exact answer text):

    {"qid": "q0007", "answer_sha": "3f2a...", "correctness": "partial", "faithful": "yes",
     "labeller": "owner", "date": "2026-12-18", "run": "artifacts/eval/runs/..."}

``labeller`` is a person ("owner") or, when marked ``model:<name>``, a second model standing in for one.

``answer_sha`` ties a label to the exact words judged, so a label never silently applies to a
different answer after the pipeline changes.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

LABELS_PATH = Path("eval/human/answer_labels_v1.jsonl")
CORRECTNESS = ("correct", "partial", "incorrect")
FAITHFUL = ("yes", "partial", "no")


def answer_sha(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


@dataclass
class HumanLabel:
    qid: str
    answer_sha: str
    correctness: str
    faithful: str
    labeller: str
    date: str
    run: str = ""
    note: str = ""


def load_human(
    path: Path = LABELS_PATH, labeller: str | None = None
) -> dict[tuple[str, str], HumanLabel]:
    """Latest label per (question, answer), optionally from one labeller only."""
    out: dict[tuple[str, str], HumanLabel] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h = HumanLabel(**json.loads(line))
                if labeller is None or h.labeller == labeller:
                    out[(h.qid, h.answer_sha)] = h
    return out


def labellers(path: Path = LABELS_PATH) -> list[str]:
    """Everyone (or every model) that has labelled answers, in order of first appearance."""
    seen: dict[str, None] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.setdefault(json.loads(line)["labeller"], None)
    return list(seen)


def save_human(label: HumanLabel, path: Path = LABELS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(label), ensure_ascii=False) + "\n")


def pick_for_labelling(records: Sequence[dict[str, Any]], n: int, seed: int = 0) -> list[dict]:
    """``n`` judged answers, spread over the judge's verdicts so every class gets checked.

    Round-robin over correct / partial / incorrect (each shuffled with ``seed``), so that rare verdicts
    are not swamped by the common one; agreement on the rare class is what tells us most.
    """
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = {c: [] for c in CORRECTNESS}
    for r in records:
        if (
            r.get("did_answer")
            and r.get("correctness") in pools
            and r.get("faithfulness") is not None
        ):
            pools[r["correctness"]].append(r)
    for pool in pools.values():
        rng.shuffle(pool)
    picked: list[dict] = []
    while len(picked) < n and any(pools.values()):
        for c in CORRECTNESS:
            if pools[c] and len(picked) < n:
                picked.append(pools[c].pop())
    return picked


def judge_faithful_class(record: dict[str, Any]) -> str | None:
    """Judge's sentence verdicts as one answer-level class, comparable with the human's."""
    f = record.get("faithfulness")
    if f is None:
        return None
    if f >= 1.0:
        return "yes"
    return "no" if f < 0.5 else "partial"


def cohen_kappa(
    a: Sequence[str], b: Sequence[str], classes: Sequence[str], weighted: bool = False
) -> float:
    """Agreement between two raters beyond what chance alone would give (1 = perfect, 0 = chance).

    kappa = (observed agreement - chance agreement) / (1 - chance agreement), where chance agreement
    comes from each rater's own class frequencies. With ``weighted`` (linear weights, ordered classes)
    a near miss ("partial" vs "correct") counts as half a disagreement.
    """
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty label lists")
    k = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    n = len(a)

    def w(i: int, j: int) -> float:
        return abs(i - j) / (k - 1) if weighted else float(i != j)

    observed = sum(w(idx[x], idx[y]) for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(w(idx[x], idx[y]) * (ca[x] / n) * (cb[y] / n) for x in classes for y in classes)
    if expected == 0:
        return 1.0
    return 1.0 - observed / expected


def confusion(a: Sequence[str], b: Sequence[str], classes: Sequence[str]) -> list[list[int]]:
    """Rows: first rater (human); columns: second rater (judge)."""
    idx = {c: i for i, c in enumerate(classes)}
    m = [[0] * len(classes) for _ in classes]
    for x, y in zip(a, b, strict=True):
        m[idx[x]][idx[y]] += 1
    return m


def agreement(records: Sequence[dict[str, Any]], labels: dict[tuple[str, str], HumanLabel]) -> dict:
    """Judge-vs-human agreement over the answers that have both a human label and a judge verdict."""
    pairs_c: list[tuple[str, str]] = []
    pairs_f: list[tuple[str, str]] = []
    for r in records:
        if not r.get("did_answer"):
            continue
        h = labels.get((r["id"], answer_sha(r.get("answer", ""))))
        if h is None:
            continue
        if r.get("correctness") in CORRECTNESS:
            pairs_c.append((h.correctness, r["correctness"]))
        jf = judge_faithful_class(r)
        if jf is not None:
            pairs_f.append((h.faithful, jf))
    out: dict[str, Any] = {}
    for name, pairs, classes in (
        ("correctness", pairs_c, CORRECTNESS),
        ("faithfulness", pairs_f, FAITHFUL),
    ):
        if not pairs:
            out[name] = {"n": 0}
            continue
        human, judge = [p[0] for p in pairs], [p[1] for p in pairs]
        top = classes[0]
        out[name] = {
            "n": len(pairs),
            "exact_agreement": sum(x == y for x, y in pairs) / len(pairs),
            "kappa": cohen_kappa(human, judge, classes),
            "weighted_kappa": cohen_kappa(human, judge, classes, weighted=True),
            # Binary view: is it fully right / fully faithful?
            "binary_agreement": sum((x == top) == (y == top) for x, y in pairs) / len(pairs),
            "confusion": confusion(human, judge, classes),
            "classes": list(classes),
            "human_counts": dict(Counter(human)),
            "judge_counts": dict(Counter(judge)),
        }
    return out
