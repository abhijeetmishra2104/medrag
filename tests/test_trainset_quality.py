from medrag.trainset.leakage import QueryIndex
from medrag.trainset.negatives import NegativeRule, candidate_pool, fused, select
from medrag.trainset.quality import (
    RuleChecker,
    longest_shared_run,
    paper_rank,
    rank_of,
    result_numbers,
)
from medrag.trainset.split import assign, clusters

PASSAGE = (
    "Statins and muscle pain. We randomised 412 adults with statin-associated muscle symptoms to "
    "coenzyme Q10 or placebo for 12 weeks. Pain scores fell by 21.4% with coenzyme Q10 (p = 0.03)."
)


def test_longest_shared_run_counts_consecutive_words():
    assert longest_shared_run("coenzyme Q10 or placebo for 12 weeks in adults", PASSAGE) == 7
    assert longest_shared_run("does CoQ10 help statin myalgia", PASSAGE) == 1
    assert longest_shared_run("", PASSAGE) == 0


def test_result_numbers_only_flags_numbers_from_the_passage():
    assert result_numbers("coenzyme Q10 lowered pain 21.4%", PASSAGE) == ["21.4%"]
    assert result_numbers("is p < 0.03 enough", PASSAGE) == ["p < 0.03"]
    assert result_numbers("coenzyme Q10 for 12 weeks in type 2 diabetes", PASSAGE) == []


def test_rule_checker_reasons_in_order():
    c = RuleChecker(QueryIndex(["Does coenzyme Q10 relieve statin muscle pain in adults?"]))
    assert c.check("keyword", "statin", PASSAGE) == "length"
    assert c.check("question", "What did this study find about muscle pain?", PASSAGE) == (
        "mentions_source"
    )
    assert c.check("question", "Did they give coenzyme Q10 or placebo for 12 weeks?", PASSAGE) == (
        "copies_passage"
    )
    assert c.check("question", "Did CoQ10 cut statin muscle pain by 21.4%?", PASSAGE) == (
        "has_result_number"
    )
    assert c.check(
        "question", "Does coenzyme Q10 relieve statin muscle pain in adults?", PASSAGE
    ) == ("eval_overlap")
    assert c.check("keyword", "CoQ10 statin myalgia supplement", PASSAGE) is None
    assert c.check("keyword", "coq10 statin MYALGIA supplement", PASSAGE) == "duplicate"


def test_rank_helpers():
    assert rank_of([5, 7, 9], 9) == 3 and rank_of([5], 1) is None
    assert paper_rank([12000, 34001, 34000], 34) == 2
    assert paper_rank([12000], 34) is None


def test_fused_and_candidate_pool_drop_own_paper_and_held_out():
    order = fused([1000, 2000, 3000], [0.9, 0.8, 0.7], [3000, 4001], [10.0, 5.0])
    assert set(order) == {1000, 2000, 3000, 4001}
    pool = candidate_pool([1000, 1001, 2000, 3000, 4001], pmid=1, held_out={3}, n=2)
    assert pool == [(3, 2000), (5, 4001)]


def test_select_applies_skip_threshold_margin_and_one_per_paper():
    cands = [(1, 1000, 1.0), (2, 2000, 9.0), (3, 3000, 4.5), (4, 3001, 4.0), (5, 5000, -2.0)]
    kept, dropped = select(cands, positive_score=6.0, rule=NegativeRule(1, 8.0, 1.0, keep=5))
    assert [pid for _, pid, _ in kept] == [3000, 5000]
    assert dropped == {"top_rank": 1, "abs_threshold": 1, "near_positive": 0, "same_paper": 1}
    kept, dropped = select(cands, positive_score=5.0, rule=NegativeRule(0, None, 1.0, keep=5))
    assert dropped["near_positive"] == 3  # 9.0, 4.5 and 4.0 are >= 5.0 - 1.0


def test_split_keeps_near_duplicates_together():
    base = (
        "We randomised 240 adults with chronic kidney disease to dapagliflozin or placebo and followed "
        "them for two years; the primary outcome was a sustained decline in kidney function, end-stage "
        "kidney disease or death from renal causes, which occurred less often with dapagliflozin."
    )
    texts = [
        base,
        base.replace("two years", "24 months"),
        "An unrelated survey of nurses' night shifts.",
    ]
    cl = clusters([10, 11, 12], texts)
    assert cl[10] == cl[11] == 10 and cl[12] == 12
    sides = assign(cl, val_share=0.5)
    assert sides[10] == sides[11]
