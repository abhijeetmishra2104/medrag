from __future__ import annotations

import numpy as np
import pytest

from medrag.ingest.dedup import MinHasher, estimated_jaccard, find_near_duplicates

BASE = (
    "We randomly assigned 200 adults aged 65 years or more to a daily walking program or to usual "
    "care for twelve weeks. Systolic blood pressure fell by 6 mmHg in the walking group and by 1 mmHg "
    "in the usual care group. A simple walking program lowered blood pressure in older adults, and "
    "the effect lasted for at least six months after the end of the program."
)
ONE_WORD_CHANGED = BASE.replace("older adults", "older people")
OTHER = (
    "Night shifts harm sleep, but the role of the gut microbiota is unclear. In a cohort of 80 "
    "nurses we linked two bacterial families with worse sleep quality, and the link remained after "
    "adjustment for diet, age and body mass index over the full year of follow up."
)


def _true_jaccard(hasher: MinHasher, a: str, b: str) -> float:
    sa, sb = set(hasher.shingles(a).tolist()), set(hasher.shingles(b).tolist())
    return len(sa & sb) / len(sa | sb)


def test_signature_shape_and_determinism() -> None:
    hasher = MinHasher()
    sig = hasher.signature(BASE)
    assert sig.shape == (128,)
    assert sig.dtype == np.uint32
    assert np.array_equal(sig, MinHasher().signature(BASE))  # same in a new object / new process
    assert not np.array_equal(sig, MinHasher(seed=2).signature(BASE))


def test_case_and_punctuation_do_not_matter() -> None:
    hasher = MinHasher()
    assert np.array_equal(hasher.signature(BASE), hasher.signature(BASE.upper().replace(",", "")))


def test_estimate_tracks_true_jaccard() -> None:
    hasher = MinHasher()
    true = _true_jaccard(hasher, BASE, ONE_WORD_CHANGED)
    est = estimated_jaccard(hasher.signature(BASE), hasher.signature(ONE_WORD_CHANGED))
    assert 0.8 < true < 1.0
    assert abs(est - true) < 0.1
    assert estimated_jaccard(hasher.signature(BASE), hasher.signature(OTHER)) < 0.1


def test_short_and_empty_texts() -> None:
    hasher = MinHasher()
    assert hasher.signature("two words").shape == (128,)
    assert hasher.signature("").shape == (128,)


def test_finds_the_copy_and_drops_the_later_row() -> None:
    hasher = MinHasher()
    texts = [OTHER, BASE, "An unrelated abstract about vitamin D in children in winter.", BASE]
    sigs = np.stack([hasher.signature(t) for t in texts])
    (dup,) = find_near_duplicates(sigs, hasher, threshold=0.8)
    assert (dup.kept, dup.dropped, dup.similarity) == (1, 3, 1.0)


def test_threshold_is_respected() -> None:
    hasher = MinHasher()
    sigs = np.stack([hasher.signature(t) for t in (BASE, ONE_WORD_CHANGED, OTHER)])
    est = estimated_jaccard(sigs[0], sigs[1])
    assert [d.dropped for d in find_near_duplicates(sigs, hasher, threshold=est)] == [1]
    assert find_near_duplicates(sigs, hasher, threshold=min(1.0, est + 0.01)) == []


def test_each_row_is_dropped_once_even_in_a_big_group() -> None:
    hasher = MinHasher()
    sigs = np.stack([hasher.signature(BASE)] * 60)  # bigger than max_bucket
    dups = find_near_duplicates(sigs, hasher, threshold=0.8, max_bucket=50)
    assert [d.dropped for d in dups] == list(range(1, 60))
    assert {d.kept for d in dups} == {0}


def test_nothing_to_compare() -> None:
    hasher = MinHasher()
    assert find_near_duplicates(np.empty((0, 128), dtype=np.uint32), hasher) == []
    assert find_near_duplicates(hasher.signature(BASE)[None, :], hasher) == []


def test_bands_must_divide_permutations() -> None:
    with pytest.raises(ValueError):
        MinHasher(num_perm=100, bands=16)
