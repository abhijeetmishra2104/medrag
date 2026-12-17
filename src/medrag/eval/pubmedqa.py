"""PubMedQA (expert-labelled set): can the answering model read an abstract and decide yes / no / maybe?

This is the "reasoning required" setting: the model sees the question and the abstract's sections
without its conclusion. It tests the answering model and prompt style, not our retrieval (PubMedQA's
papers are older than our corpus). The test split is the official 500 questions; a fixed random sample
(a prefix of a fixed
shuffle) is used here because the free answering quota is about 100 requests a day.
Source: github.com/pubmedqa/pubmedqa (MIT licence), downloaded for local use and never committed.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from medrag.eval.draft import parse_json
from medrag.eval.templates import load_eval_prompt
from medrag.llm.base import LLMError
from medrag.logs import get_logger

log = get_logger(__name__)

BASE_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/"
FILES = ("ori_pqal.json", "test_ground_truth.json")
LABELS = ("yes", "no", "maybe")


@dataclass
class PubMedQAItem:
    pmid: str
    question: str
    context: str
    label: str


def download(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = root / name
        if not path.exists():
            r = httpx.get(BASE_URL + name, timeout=120, follow_redirects=True)
            r.raise_for_status()
            path.write_bytes(r.content)


def load_test(root: Path, sample: int | None = None, seed: int = 0) -> list[PubMedQAItem]:
    data = json.loads((root / "ori_pqal.json").read_text(encoding="utf-8"))
    truth = json.loads((root / "test_ground_truth.json").read_text(encoding="utf-8"))
    items = []
    for pmid in sorted(truth):
        d = data[pmid]
        sections = [
            f"{label}: {text}" if label else text
            for label, text in zip(d.get("LABELS") or [], d["CONTEXTS"], strict=False)
        ]
        items.append(PubMedQAItem(pmid, d["QUESTION"], "\n".join(sections), truth[pmid]))
    if sample is not None and sample < len(items):
        # A fixed shuffle, then the first ``sample``: a bigger sample later contains the smaller one, so
        # extending it re-uses every cached answer.
        random.Random(seed).shuffle(items)
        items = items[:sample]
    return items


def macro_f1(gold: list[str], pred: list[str]) -> float:
    """Mean of the per-class F1 scores over yes, no and maybe (each class counts equally)."""
    scores = []
    for c in LABELS:
        tp = sum(1 for g, p in zip(gold, pred, strict=True) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred, strict=True) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred, strict=True) if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(scores) / len(scores)


def answer_all(items: list[PubMedQAItem], llm: Any, max_tokens: int = 1024) -> list[dict]:
    """One model call per question. Stops early (marking the rest) if the daily quota runs out."""
    prompt = load_eval_prompt("pubmedqa_v1")
    out: list[dict] = []
    quota = False
    for n, item in enumerate(items, start=1):
        rec: dict[str, Any] = {"pmid": item.pmid, "label": item.label, "prediction": None}
        if quota:
            rec["error"] = "skipped: daily limit"
            out.append(rec)
            continue
        t0 = time.perf_counter()
        try:
            reply = llm.generate(
                prompt.render(question=item.question, context=item.context),
                temperature=0.0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            decision = str(parse_json(reply.text).get("decision", "")).strip().lower()
            rec["prediction"] = decision if decision in LABELS else None
            rec["cached"] = reply.cached
            rec["usage"] = reply.usage
            if rec["prediction"] is None:
                rec["error"] = f"unreadable decision {decision!r}"
        except (LLMError, ValueError) as exc:
            rec["error"] = str(exc)[:300]
            if "429" in str(exc) and "per day" in str(exc):
                quota = True
        rec["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out.append(rec)
        if n % 25 == 0:
            log.info("pubmedqa.progress", extra={"fields": {"done": n, "of": len(items)}})
    return out


def score(records: list[dict]) -> dict[str, Any]:
    """Accuracy and macro-F1 over answered questions; an unreadable reply counts as wrong."""
    done = [r for r in records if not str(r.get("error", "")).startswith("skipped")]
    gold = [r["label"] for r in done]
    pred = [r["prediction"] or "invalid" for r in done]
    correct = [float(g == p) for g, p in zip(gold, pred, strict=True)]
    return {
        "n": len(done),
        "skipped": len(records) - len(done),
        "accuracy_values": correct,
        "accuracy": sum(correct) / len(correct) if correct else float("nan"),
        "macro_f1": macro_f1(gold, pred) if gold else float("nan"),
        "predicted": dict(Counter(pred)),
        "gold": dict(Counter(gold)),
        "invalid": sum(1 for p in pred if p == "invalid"),
    }
