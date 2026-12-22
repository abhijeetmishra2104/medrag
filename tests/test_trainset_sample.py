import numpy as np
import pytest

from medrag.trainset.sample import allocate, ptype_group, spherical_kmeans, stable_unit, year_band


def test_ptype_group_takes_the_strongest_evidence_type_first():
    assert ptype_group(["Journal Article", "Review", "Meta-Analysis"]) == (
        "systematic review / meta-analysis"
    )
    assert ptype_group(["Randomized Controlled Trial", "Review"]) == "randomized trial"
    assert ptype_group(["Journal Article"]) == "other article"


def test_year_band_edges():
    assert [year_band(y) for y in (None, 2023, 2024, 2025, 2026, 2027)] == [
        "<=2023",
        "<=2023",
        "2024",
        "2025",
        ">=2026",
        ">=2026",
    ]


def test_allocate_is_proportional_with_a_floor_and_exact_total():
    seats = allocate({"big": 900, "mid": 90, "tiny": 3, "one": 1}, total=100, floor=2)
    assert sum(seats.values()) == 100
    assert seats["one"] == 1 and seats["tiny"] >= 2
    assert seats["big"] > 8 * seats["mid"]


def test_allocate_rejects_a_total_below_the_floor():
    with pytest.raises(ValueError):
        allocate({"a": 5, "b": 5}, total=3, floor=2)


def test_allocate_takes_everything_when_asked_for_more_than_exists():
    assert allocate({"a": 3, "b": 4}, total=50) == {"a": 3, "b": 4}


def test_stable_unit_is_fixed_by_key_and_seed():
    assert stable_unit("x", 0) == stable_unit("x", 0)
    assert stable_unit("x", 0) != stable_unit("x", 1)
    assert 0 <= stable_unit("y", 3) < 1


def test_spherical_kmeans_separates_two_obvious_groups():
    rng = np.random.default_rng(0)
    a = np.array([1.0, 0, 0]) + rng.normal(0, 0.05, (50, 3))
    b = np.array([0, 1.0, 0]) + rng.normal(0, 0.05, (50, 3))
    x = np.concatenate([a, b]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = spherical_kmeans(x, 2, seed=1)
    assign = np.argmax(x @ c.T, axis=1)
    assert len(set(assign[:50])) == 1 and len(set(assign[50:])) == 1
    assert assign[0] != assign[50]
