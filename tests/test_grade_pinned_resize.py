import pytest

from experiments.structure import grade_pinned_resize as g
from tests.test_pinned_resize import example


def test_budget_and_pins():
    p, _ = example()
    with pytest.raises(ValueError):
        g.unpinned(p, "a", {"vertices": {"a": p.panels["a"].vertices.tolist()}})
    with pytest.raises(ValueError):
        g.unpinned(p, "a", {"vertices": {"b": (p.panels["b"].vertices + 6).tolist()}})


def test_common_success_and_weights():
    rows = [
        {"a": {"ok": 1, "motion": 1200}, "b": {"ok": 1, "motion": 2500}},
        {"a": {"ok": 0, "motion": 0}, "b": {"ok": 1, "motion": 1600}},
    ]
    z = g.compare(rows, "a", "b")
    assert z["ok"] == -0.5 and z["shared"] == -1300 and z["loss"] == 1
    assert g.bootstrap([120, None], ["a", "b"]) == [120, 120, 120]
    assert g.bootstrap([5, 10, 15], ["a", "b", "a"]) == [10, 10, 10]
