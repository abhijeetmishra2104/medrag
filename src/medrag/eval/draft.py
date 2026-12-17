"""Draft golden-set questions from the corpus with a language model (the "writer").

The writer only drafts. Every question is then checked by the relevance judge (``pool.py``) and reviewed
by a person before it counts. Steps:

1. **Sample seed papers** at random but repeatably: each PMID gets a hash-based random key and the
   smallest keys win, so the same seed always picks the same papers. Only abstracts of 150-450 words
   are used (long enough to hold a finding, short enough to read).
2. **Single-paper questions** (single_fact, yes_no, numeric): one abstract + the wanted type.
3. **Synthesis questions**: a seed paper plus the one or two papers that share the most MeSH major
   topics with it. MeSH (the NLM's subject headings) groups papers by topic without using our own
   retriever, so the groups are not biased towards what dense search already finds.
4. **Unanswerable questions**: near misses written from an abstract (same topic, a detail no paper
   reports), plus questions about invented drugs and diseases.
5. **Personal-advice questions** the system must refuse.

Every reply is JSON; the writer may skip an abstract that cannot support a good question.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from medrag.eval.golden import GoldenItem
from medrag.eval.templates import EvalPrompt, load_eval_prompt
from medrag.ingest.build import read_corpus
from medrag.llm.base import LLMError
from medrag.logs import get_logger

log = get_logger(__name__)

DOC_COLUMNS = ["pmid", "title", "abstract", "journal", "year", "publication_types", "mesh_major"]

# Check tags and very broad headings say nothing about the topic.
_BROAD_MESH = {
    "Humans",
    "Animals",
    "Female",
    "Male",
    "Adult",
    "Middle Aged",
    "Aged",
    "Child",
    "Adolescent",
    "Young Adult",
    "Mice",
    "Rats",
    "Retrospective Studies",
    "Prospective Studies",
    "Cross-Sectional Studies",
    "Treatment Outcome",
    "Risk Factors",
}


def hash_key(seed: int, pmid: int) -> int:
    """A random-looking but fixed number for each (seed, PMID) pair."""
    return int.from_bytes(hashlib.sha1(f"{seed}:{pmid}".encode()).digest()[:8], "big")


@dataclass
class Doc:
    pmid: int
    title: str
    abstract: str
    journal: str
    year: int | None
    publication_types: list[str]
    mesh_major: list[str]

    @property
    def study_types(self) -> str:
        kept = [t for t in self.publication_types if t != "Journal Article"]
        return ", ".join(kept) or "journal article"


def sample_pmids(
    corpus_dir: Path,
    n: int,
    seed: int,
    *,
    min_words: int = 150,
    max_words: int = 450,
    exclude: Iterable[int] = (),
) -> list[int]:
    """``n`` PMIDs whose abstracts have ``min_words``..``max_words`` words, chosen by hash order."""
    skip = set(exclude)
    heap: list[tuple[int, int]] = []  # (-key, pmid): a max-heap of the n smallest keys
    for batch in read_corpus(corpus_dir, ["pmid", "n_words"]):
        words = batch.column("n_words")
        keep = pc.and_(pc.greater_equal(words, min_words), pc.less_equal(words, max_words))
        for pmid in batch.column("pmid").filter(keep).to_pylist():
            if pmid in skip:
                continue
            item = (-hash_key(seed, pmid), pmid)
            if len(heap) < n:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    return [pmid for _, pmid in sorted(heap, reverse=True)]


def fetch_docs(corpus_dir: Path, pmids: Iterable[int]) -> dict[int, Doc]:
    wanted = pa.array(sorted(set(pmids)), pa.int64())
    out: dict[int, Doc] = {}
    for batch in read_corpus(corpus_dir, DOC_COLUMNS):
        hit = batch.filter(pc.is_in(batch.column("pmid"), value_set=wanted))
        for row in hit.to_pylist():
            out[row["pmid"]] = Doc(**row)
    return out


def mesh_neighbours(corpus_dir: Path, seeds: list[int], *, max_neighbours: int = 2) -> dict:
    """For each seed PMID, the papers sharing the most specific MeSH major topics (at least two).

    Topics used by more than 2,000 papers are ignored as too broad. Ties are broken by hash order.
    """
    seed_set = set(seeds)
    topics: dict[int, set[str]] = {}
    index: dict[str, list[int]] = defaultdict(list)
    for batch in read_corpus(corpus_dir, ["pmid", "mesh_major", "n_words"]):
        for pmid, mesh, words in zip(
            batch.column("pmid").to_pylist(),
            batch.column("mesh_major").to_pylist(),
            batch.column("n_words").to_pylist(),
            strict=True,
        ):
            terms = {m for m in mesh if m not in _BROAD_MESH}
            if pmid in seed_set:
                topics[pmid] = terms
            if words >= 120:
                for t in terms:
                    index[t].append(pmid)
    out: dict[int, list[int]] = {}
    for seed in seeds:
        counts: Counter[int] = Counter()
        for t in topics.get(seed, ()):
            members = index.get(t, [])
            if len(members) <= 2000:
                counts.update(members)
        counts.pop(seed, None)
        best = sorted(
            (p for p, c in counts.items() if c >= 2),
            key=lambda p: (-counts[p], hash_key(0, p)),
        )
        if best:
            out[seed] = best[:max_neighbours]
    return out


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> dict[str, Any]:
    """The first JSON object in a reply (tolerates ```json fences and text around it)."""
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(cleaned[start : end + 1])


def abstract_block(doc: Doc) -> str:
    return (
        f"PMID {doc.pmid} ({doc.journal}, {doc.year}, {doc.study_types})\n"
        f"Title: {doc.title}\n{doc.abstract}"
    )


class Writer:
    """Calls the writer model through ``LLMClient`` (cached: re-running the draft costs nothing)."""

    def __init__(self, llm: Any, max_tokens: int = 2048) -> None:
        self.llm = llm
        self.max_tokens = max_tokens
        self.calls = 0
        self.failures = 0

    def ask(self, prompt: EvalPrompt, **fields: object) -> dict[str, Any] | None:
        messages = prompt.render(**fields)
        self.calls += 1
        try:
            reply = self.llm.generate(
                messages,
                temperature=0.0,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            return parse_json(reply.text)
        except (LLMError, ValueError) as exc:
            self.failures += 1
            log.warning("draft.failed", extra={"fields": {"prompt": prompt.id, "error": str(exc)}})
            return None

    def origin(self, prompt: EvalPrompt) -> dict[str, str]:
        return {"model": self.llm.name, "prompt": prompt.id, "prompt_sha": prompt.sha}


# A question that points at one paper ("the study", "this trial") cannot be asked by someone who has not
# read it. Named trials ("the SELECT trial") do not match: a word must sit between "the" and "trial".
_DEICTIC = re.compile(
    r"\b(this|that|these|the|said)\s+(study|studies|paper|article|trial|cohort|analysis|review|authors?)\b",
    re.IGNORECASE,
)


def points_at_a_paper(question: str) -> bool:
    return bool(_DEICTIC.search(question))


def _clean_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def draft_single(writer: Writer, doc: Doc, qtype: str) -> GoldenItem | None:
    prompt = load_eval_prompt("write_question_v1")
    data = writer.ask(
        prompt,
        qtype=qtype,
        pmid=doc.pmid,
        journal=doc.journal,
        year=doc.year,
        study_types=doc.study_types,
        title=doc.title,
        abstract=doc.abstract,
    )
    if not data or data.get("skip") or not data.get("question"):
        return None
    if points_at_a_paper(str(data["question"])):
        return None
    difficulty = data.get("difficulty", "medium")
    return GoldenItem(
        id="",
        question=str(data["question"]).strip(),
        gold_answer=str(data.get("gold_answer", "")).strip(),
        key_facts=_clean_list(data.get("key_facts")),
        qtype=qtype,  # type: ignore[arg-type]
        expected="answer",
        source_pmids=[doc.pmid],
        difficulty=difficulty if difficulty in ("easy", "medium", "hard") else "medium",
        origin=writer.origin(prompt),
    )


def draft_synthesis(writer: Writer, docs: list[Doc]) -> GoldenItem | None:
    prompt = load_eval_prompt("write_synthesis_v1")
    data = writer.ask(prompt, abstracts="\n\n".join(abstract_block(d) for d in docs))
    if not data or data.get("skip") or not data.get("question"):
        return None
    if points_at_a_paper(str(data["question"])):
        return None
    given = {d.pmid for d in docs}
    used = [int(p) for p in data.get("used_pmids", []) if str(p).isdigit() and int(p) in given]
    if len(set(used)) < 2:
        return None
    difficulty = data.get("difficulty", "hard")
    return GoldenItem(
        id="",
        question=str(data["question"]).strip(),
        gold_answer=str(data.get("gold_answer", "")).strip(),
        key_facts=_clean_list(data.get("key_facts")),
        qtype="synthesis",
        expected="answer",
        source_pmids=sorted(set(used)),
        difficulty=difficulty if difficulty in ("medium", "hard") else "hard",
        origin=writer.origin(prompt),
    )


def draft_unanswerable(writer: Writer, doc: Doc) -> GoldenItem | None:
    prompt = load_eval_prompt("write_unanswerable_v1")
    data = writer.ask(
        prompt,
        pmid=doc.pmid,
        journal=doc.journal,
        year=doc.year,
        title=doc.title,
        abstract=doc.abstract,
    )
    if not data or data.get("skip") or not data.get("question"):
        return None
    if points_at_a_paper(str(data["question"])):
        return None
    why = str(data.get("why_unanswerable", "")).strip()
    return GoldenItem(
        id="",
        question=str(data["question"]).strip(),
        gold_answer=f"The papers do not answer this. {why}".strip(),
        qtype="unanswerable",
        expected="abstain",
        source_pmids=[doc.pmid],  # the paper it was written from: on topic, but does not answer
        difficulty="hard",
        origin=writer.origin(prompt) | {"variant": "near_miss"},
    )


def draft_list(writer: Writer, prompt_id: str, n: int, topics: str) -> list[str]:
    prompt = load_eval_prompt(prompt_id)
    data = writer.ask(prompt, n=n, topics=topics)
    return _clean_list((data or {}).get("questions"))[:n]
