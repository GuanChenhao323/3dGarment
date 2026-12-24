import pytest

from experiments.structure import reader_failures as s


def test_exclusive():
    a = {
        "complete": 1,
        "n_gt": 5,
        "n_pred": 5,
        "matched": 5,
        "full_rule": 0,
        "generation_rejected": 0,
    }
    assert s.classify([1, 1, 1, 0], a, 0) == "rules"
    assert s.classify([1, 1, 1, 0], {**a, "full_rule": 1}, 0) == "own"
    b = {**a, "matched": 4, "complete": 0}
    assert s.classify([1, 0, 0, 0], b, 1) == "incomplete"
    assert s.classify([1, 0, 0, 0], {**b, "n_pred": 6}, 1) == "over"
    with pytest.raises(ValueError):
        s.classify([1, 1, 1, 1], a, 1)


def test_strict_majority():
    a = {"stage": "under", "lost": 1}
    b = {"stage": "over", "lost": 0}
    assert s.decide([a, b])["priority"] == "mixed"
    assert s.decide([a, a, b])["priority"] == "under"
    assert (
        s.decide([a, a, {**b, "lost": 1}, {**b, "lost": 1}, b])["priority"] == "mixed"
    )
    assert s.decide([])["priority"] == "mixed"
