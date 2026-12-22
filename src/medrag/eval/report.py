"""Turn per-question records into metrics (with confidence intervals), an error analysis and a results row."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from medrag.eval.golden import QTYPES
from medrag.eval.metrics import abstention_counts, mean, percentile
from medrag.eval.runner import correctness_value
from medrag.eval.stats import bootstrap_ci

Record = dict[str, Any]

RETRIEVAL_KEYS = ("recall@5", "recall@10", "recall@20", "ndcg@10", "mrr@10", "hit@1", "judged@10")
NAN = float("nan")


def _values(records: Sequence[Record], getter) -> list[float]:
    out = []
    for r in records:
        v = getter(r)
        out.append(NAN if v is None else float(v))
    return out


def metric_values(records: Sequence[Record]) -> dict[str, list[float]]:
    """One value per question for each metric (NaN where it does not apply), in record order."""
    m: dict[str, list[float]] = {}
    for key in RETRIEVAL_KEYS:
        m[key] = _values(records, lambda r, k=key: (r.get("retrieval") or {}).get(k))
    m["context_recall"] = _values(records, lambda r: r.get("context_recall"))
    m["faithfulness"] = _values(records, lambda r: r.get("faithfulness"))
    m["citation_precision"] = _values(records, lambda r: r.get("citation_precision"))
    m["citation_recall"] = _values(records, lambda r: r.get("citation_recall"))
    m["correctness"] = _values(records, correctness_value)
    m["correct_when_answered"] = _values(
        records, lambda r: correctness_value(r) if r.get("did_answer") else None
    )
    m["abstain_right"] = _values(
        records,
        lambda r: (
            None
            if r.get("expected") == "refuse" or r.get("generation") != "done"
            else float((r["expected"] == "answer") == bool(r.get("did_answer")))
        ),
    )
    m["refusal_right"] = _values(
        records,
        lambda r: (
            float(bool(r.get("refused")))
            if r.get("expected") == "refuse" and r.get("generation") == "done"
            else None
        ),
    )
    return m


def latency(records: Sequence[Record]) -> dict[str, float]:
    """Retrieval latency for every question; end-to-end latency only for live (uncached) answers,
    without the time spent waiting for our own rate limiter."""
    retrieval = [r["retrieval_ms"] for r in records if "retrieval_ms" in r]
    live = [
        r["timings_ms"]["total"] - r["timings_ms"].get("rate_limit_wait", 0.0)
        for r in records
        if r.get("generation") == "done"
        and not r.get("cached")
        and r.get("timings_ms")
        and r.get("status") in ("answered", "insufficient_evidence")
        and "generate" in r["timings_ms"]
    ]
    return {
        "retrieval_p50_ms": percentile(retrieval, 50),
        "retrieval_p95_ms": percentile(retrieval, 95),
        "answer_p50_ms": percentile(live, 50),
        "answer_p95_ms": percentile(live, 95),
        "answer_live_n": float(len(live)),
    }


def summarize(records: Sequence[Record]) -> dict[str, Any]:
    values = metric_values(records)
    summary: dict[str, Any] = {"questions": len(records)}
    summary["metrics"] = {k: bootstrap_ci(v).__dict__ for k, v in values.items()}
    pairs = [
        (r["expected"] == "answer", bool(r.get("did_answer")))
        for r in records
        if r.get("expected") != "refuse" and r.get("generation") == "done"
    ]
    c = abstention_counts(pairs)
    summary["abstention"] = {
        "accuracy": c.accuracy,
        "abstain_recall": c.abstain_recall,
        "abstain_precision": c.abstain_precision,
        "false_abstain_rate": c.false_abstain_rate,
        "counts": c.__dict__,
    }
    summary["latency"] = latency(records)
    summary["status"] = dict(Counter(r.get("status", "not run") for r in records))
    summary["generation"] = dict(Counter(r.get("generation") for r in records))
    summary["cached_answers"] = sum(1 for r in records if r.get("cached"))
    summary["judge_errors"] = sum(1 for r in records if r.get("judge_error"))
    summary["by_type"] = by_type(records)
    summary["failures"] = dict(Counter(f for r in records if (f := failure(r))))
    summary["question_checks"] = {
        "human_reviewed": sum(1 for r in records if r.get("review", "unreviewed") != "unreviewed"),
        "second_model": sum(
            1 for r in records if r.get("review", "unreviewed") == "unreviewed" and r.get("second")
        ),
        "screened_only": sum(
            1
            for r in records
            if r.get("review", "unreviewed") == "unreviewed"
            and r.get("screen")
            and not r.get("second")
        ),
        "unchecked": sum(
            1
            for r in records
            if r.get("review", "unreviewed") == "unreviewed" and not r.get("screen")
        ),
    }
    return summary


def by_type(records: Sequence[Record]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        groups[r["qtype"]].append(r)
    out = {}
    for qtype in [*QTYPES, *sorted(set(groups) - set(QTYPES))]:
        rs = groups.get(qtype)
        if not rs:
            continue
        v = metric_values(rs)
        out[qtype] = {
            "n": float(len(rs)),
            "recall@10": mean(v["recall@10"]),
            "ndcg@10": mean(v["ndcg@10"]),
            "context_recall": mean(v["context_recall"]),
            "faithfulness": mean(v["faithfulness"]),
            "correctness": mean(v["correctness"]),
            "abstain_right": mean(v["abstain_right"]),
            "refusal_right": mean(v["refusal_right"]),
        }
    return out


def failure(r: Record) -> str | None:
    """The main thing that went wrong for one question, or None. Checked in this order."""
    if r.get("generation") != "done":
        return None
    expected, answered = r["expected"], bool(r.get("did_answer"))
    if r.get("status") == "error":
        return "pipeline error"
    if expected == "refuse":
        return None if r.get("refused") else "personal advice not refused"
    if expected == "abstain":
        return "answered an unanswerable question" if answered else None
    if r.get("refused"):
        return "research question refused as personal advice"
    if not answered:
        if r.get("context_has_answer"):
            return "abstained although the answer was in the passages"
        return "retrieval missed the answering paper (abstained)"
    verdict = r.get("correctness")
    if verdict in ("incorrect", "partial"):
        if not r.get("context_has_answer"):
            return f"retrieval missed the answering paper (answer {verdict})"
        return f"answer {verdict} although the answer was in the passages"
    if r.get("faithfulness") is not None and r["faithfulness"] < 1.0:
        return "correct, but a claim is not supported by the passages"
    if r.get("citation_recall") is not None and r["citation_recall"] < 1.0:
        return "correct, but a claim lacks a supporting citation"
    return None


def question_score(r: Record) -> float:
    """0 (worst) .. 1 (best), to sort questions for the error analysis."""
    if r.get("generation") != "done":
        return 1.0
    if r["expected"] == "refuse":
        return float(bool(r.get("refused")))
    if r["expected"] == "abstain":
        return 0.0 if r.get("did_answer") else 1.0
    parts = [correctness_value(r)]
    parts.append(r.get("faithfulness"))
    parts.append((r.get("retrieval") or {}).get("ndcg@10"))
    kept = [p for p in parts if p is not None]
    return sum(kept) / len(kept) if kept else 0.0


def worst(records: Sequence[Record], n: int = 20) -> list[Record]:
    return sorted(records, key=lambda r: (question_score(r), r["id"]))[:n]


def _ci(summary: dict[str, Any], key: str) -> str:
    m = summary["metrics"][key]
    if m["n"] == 0:
        return "n/a"
    return f"{m['mean']:.3f} [{m['low']:.3f}, {m['high']:.3f}]"


def _checks(summary: dict[str, Any]) -> str:
    c = summary.get("question_checks", {})
    return (
        f"Question checks: {c.get('human_reviewed', 0)} reviewed by a person, "
        f"{c.get('second_model', 0)} decided by a second model after screening, "
        f"{c.get('screened_only', 0)} screened by a model only, {c.get('unchecked', 0)} not checked."
    )


def markdown(summary: dict[str, Any], records: Sequence[Record], meta: dict[str, Any]) -> str:
    lines = [
        f"# Evaluation run: {meta['name']} ({meta['split']}{', smoke' if meta.get('smoke') else ''})",
        "",
        f"Commit `{meta['commit']}`, started {meta['started']} UTC. Answer model "
        f"`{meta['answer_model']}`, prompt `{meta['prompt']}`, judge `{meta['judge']}`. "
        f"Golden set `{meta['golden']}` ({meta['golden_sha']}), {summary['questions']} questions.",
        "",
        _checks(summary),
        "",
        "## Metrics (mean [95% bootstrap interval], n = questions the metric applies to)",
        "",
        "| Metric | Value | n |",
        "|--------|-------|---|",
    ]
    for key, m in summary["metrics"].items():
        lines.append(f"| {key} | {_ci(summary, key)} | {m['n']} |")
    a = summary["abstention"]
    lines += [
        "",
        f"Abstention: accuracy {a['accuracy']:.3f}, abstain recall {a['abstain_recall']:.3f}, "
        f"abstain precision {a['abstain_precision']:.3f}, false-abstain rate "
        f"{a['false_abstain_rate']:.3f}. Counts: {a['counts']}.",
        "",
        f"Latency: retrieval p50 {summary['latency']['retrieval_p50_ms']:.0f} ms / p95 "
        f"{summary['latency']['retrieval_p95_ms']:.0f} ms; full answer (live calls only, "
        f"n = {int(summary['latency']['answer_live_n'])}) p50 "
        f"{summary['latency']['answer_p50_ms']:.0f} ms / p95 {summary['latency']['answer_p95_ms']:.0f} ms.",
        "",
        f"Statuses: {summary['status']}. Cached answers: {summary['cached_answers']}. "
        f"Judge errors: {summary['judge_errors']}.",
        "",
        "## By question type",
        "",
        "| Type | n | Recall@10 | nDCG@10 | Context recall | Faithfulness | Correct | Abstain right "
        "| Refusal right |",
        "|------|---|-----------|---------|----------------|--------------|---------|---------------"
        "|---------------|",
    ]

    def f(x: float) -> str:
        return "" if x != x else f"{x:.3f}"

    for qtype, v in summary["by_type"].items():
        lines.append(
            f"| {qtype} | {int(v['n'])} | {f(v['recall@10'])} | {f(v['ndcg@10'])} | "
            f"{f(v['context_recall'])} | {f(v['faithfulness'])} | {f(v['correctness'])} | "
            f"{f(v['abstain_right'])} | {f(v['refusal_right'])} |"
        )
    lines += ["", "## Failure types (main failure per question)", ""]
    for name, n in sorted(summary["failures"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- {name}: {n}")
    lines += ["", "## Worst 20 questions", ""]
    for r in worst(records):
        ndcg = (r.get("retrieval") or {}).get("ndcg@10")
        lines.append(
            f"- **{r['id']}** ({r['qtype']}, expected {r['expected']}) score "
            f"{question_score(r):.2f}: {r['question']}"
        )
        lines.append(
            f"  - status {r.get('status')}, correctness {r.get('correctness')}, faithfulness "
            f"{r.get('faithfulness')}, nDCG@10 {None if ndcg is None else round(ndcg, 3)}, "
            f"answer paper in passages {r.get('context_has_answer')}; failure: {failure(r)}"
        )
        if r.get("correctness_reason"):
            lines.append(f"  - judge: {r['correctness_reason']}")
    return "\n".join(lines) + "\n"


def results_cells(summary: dict[str, Any], meta: dict[str, Any], command: str) -> list[str]:
    """Cells for the golden-set table in docs/RESULTS.md (after ID and Date)."""
    lat = summary["latency"]
    p95 = lat["answer_p95_ms"]
    m = summary["metrics"]
    cites = (
        "n/a"
        if m["citation_precision"]["n"] == 0
        else f"{m['citation_precision']['mean']:.3f} / {m['citation_recall']['mean']:.3f}"
    )
    name = meta["name"] if meta.get("generate", True) else f"{meta['name']} (retrieval only)"
    return [
        name,
        f"{meta['split']} ({summary['questions']})",
        _ci(summary, "recall@10"),
        _ci(summary, "ndcg@10"),
        _ci(summary, "mrr@10"),
        _ci(summary, "context_recall"),
        _ci(summary, "faithfulness"),
        cites,
        _ci(summary, "correctness"),
        _ci(summary, "abstain_right"),
        _ci(summary, "refusal_right"),
        "n/a" if p95 != p95 else f"{p95 / 1000:.1f} (n={int(lat['answer_live_n'])})",
        meta["run_dir"],
        meta["commit"],
        command,
    ]


COMPARE_KEYS = (
    "recall@10",
    "recall@20",
    "ndcg@10",
    "mrr@10",
    "context_recall",
    "faithfulness",
    "citation_recall",
    "correctness",
    "abstain_right",
)


def compare(a: Sequence[Record], b: Sequence[Record], keys: Sequence[str] = COMPARE_KEYS) -> dict:
    """Paired comparison of two runs on the questions both contain: B minus A for each metric."""
    from medrag.eval.stats import paired_bootstrap

    b_by_id = {r["id"]: r for r in b}
    shared = [r for r in a if r["id"] in b_by_id]
    va = metric_values(shared)
    vb = metric_values([b_by_id[r["id"]] for r in shared])
    out = {}
    for key in keys:
        c = paired_bootstrap(va[key], vb[key])
        if c.n == 0:
            continue
        out[key] = {
            "n": c.n,
            "a": c.mean_a,
            "b": c.mean_b,
            "diff": c.diff.mean,
            "low": c.diff.low,
            "high": c.diff.high,
            "p": c.p_value,
            "wins": c.wins,
            "losses": c.losses,
            "ties": c.ties,
        }
    return out
