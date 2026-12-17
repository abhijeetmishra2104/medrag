"""Context builder: one passage per paper, token budget, ordering, numbering."""

from __future__ import annotations

from medrag.rag.context import (
    ContextConfig,
    build_context,
    estimate_tokens,
    group_by_paper,
    merge_texts,
    order_edges,
)
from tests.fakes import chunk


def test_merge_texts_drops_the_shared_overlap_sentence() -> None:
    a = "First sentence. Second sentence. The overlap sentence."
    b = "The overlap sentence. Fourth sentence."
    assert (
        merge_texts(a, b)
        == "First sentence. Second sentence. The overlap sentence. Fourth sentence."
    )


def test_merge_texts_without_overlap_joins_with_a_space() -> None:
    assert merge_texts("One.", "Two.") == "One. Two."


def test_group_by_paper_keeps_rank_of_best_chunk() -> None:
    groups = group_by_paper([chunk(1, 0.5), chunk(2, 0.9), chunk(1, 0.8, index=1, n_chunks=2)])
    assert [[c.chunk_id for c in g] for g in groups] == [["2-0"], ["1-1", "1-0"]]


def test_chunks_of_one_paper_become_one_passage_in_reading_order() -> None:
    # Retrieved best-first (1, 0, 2); each chunk starts with the last sentence of the one before it.
    chunks = [
        chunk(7, 0.9, "Overlap one. Middle part. Overlap two.", index=1, n_chunks=3),
        chunk(7, 0.8, "Start part. Overlap one.", index=0, n_chunks=3),
        chunk(7, 0.7, "Overlap two. End part.", index=2, n_chunks=3),
    ]
    [p] = build_context(chunks, ContextConfig())
    assert p.number == 1 and p.pmid == 7 and p.score == 0.9
    assert p.text == "Start part. Overlap one. Middle part. Overlap two. End part."
    assert p.chunk_ids == ["7-1", "7-0", "7-2"]


def test_gap_between_chunks_is_marked() -> None:
    chunks = [chunk(7, 0.9, "Part A.", index=0, n_chunks=3), chunk(7, 0.8, "Part C.", index=2)]
    [p] = build_context(chunks, ContextConfig())
    assert p.text == "Part A. [...] Part C."


def test_max_passages_and_numbering() -> None:
    chunks = [chunk(i, 1 - i / 10) for i in range(1, 9)]
    passages = build_context(chunks, ContextConfig(max_passages=3))
    assert [(p.number, p.pmid) for p in passages] == [(1, 1), (2, 2), (3, 3)]


def test_budget_skips_a_paper_too_long_and_keeps_filling() -> None:
    long_text = "word " * 2000  # about 2,500 tokens
    chunks = [chunk(1, 0.9), chunk(2, 0.8, long_text), chunk(3, 0.7)]
    passages = build_context(chunks, ContextConfig(context_tokens=200))
    assert [p.pmid for p in passages] == [1, 3]
    assert sum(p.tokens for p in passages) <= 200


def test_budget_falls_back_to_the_best_chunk_of_a_long_paper() -> None:
    big = "word " * 300  # about 375 tokens each
    chunks = [chunk(1, 0.9, big, index=0, n_chunks=2), chunk(1, 0.8, big, index=1, n_chunks=2)]
    [p] = build_context(chunks, ContextConfig(context_tokens=500))
    assert p.chunk_ids == ["1-0"]


def test_edges_order_puts_best_passages_at_both_ends() -> None:
    assert order_edges(list(range(1, 7))) == [1, 3, 5, 6, 4, 2]  # type: ignore[arg-type]
    chunks = [chunk(i, 1 - i / 10) for i in range(1, 6)]
    passages = build_context(chunks, ContextConfig(order="edges"))
    assert [p.pmid for p in passages] == [1, 3, 5, 4, 2]
    assert [p.number for p in passages] == [1, 2, 3, 4, 5]


def test_estimate_tokens_is_four_characters_per_token() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_passage_metadata_helpers() -> None:
    [p] = build_context(
        [chunk(123, 0.9, publication_types=["Journal Article", "Randomized Controlled Trial"])],
        ContextConfig(),
    )
    assert p.study_types == ["Randomized Controlled Trial"]
    assert p.url == "https://pubmed.ncbi.nlm.nih.gov/123/"
    assert (p.journal, p.year) == ("J Test", 2025)
