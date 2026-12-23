import numpy as np
import pytest

from experiments.structure import contact_preference as s


def test_self_join_and_empty_slot():
    panel = ((1, "a", 1, 0, 1), (1, "a", -1, 0, 1))
    isolated = ((1, "", 0, 0, 0),)
    e = s.events({"a": panel, "b": isolated})
    assert e["total", 0] == (2, 1) and e["slot", "a"] == ("a", "a")
    assert e["pair", ("a", "a")] == 1 and e["roles", ("a", "a")] == (1,)
    raw = {("a", panel): [0], ("b", isolated): [0, 1]}
    w = np.array([[0.75, 0.25], [0.1, 0.9]])
    bank = s.Evidence(raw, w, w)
    assert bank.value(("slot", "a"), None, 0)[1] == pytest.approx(0.25)
    assert bank.value(("slot", "b"), (), 0)[1] == 1
    assert bank.value(("slot", "c"), None, 0)[1] == 1
    z = s.events({"b": isolated})
    a, b = [s.vector(e, z, -0.4, 1, bank, i) for i in (0, 1)]
    assert a[: s.BASE] == b[: s.BASE] and a[s.BASE :] != b[s.BASE :]


def test_weight_per_query_and_gradient():
    data = [(np.array([[2.0, 0], [1.0, 2], [1.0, 1]]), 1), (np.eye(2), 1)]
    d, w = s.differences(data, 2)
    assert np.allclose(w, [0.75, 0.25, 1])
    assert np.allclose(d[0], [-1.0, 2.0])
    r = s.fit(data, 2)
    assert r["coef"][1] > 0 and r["max_gradient"] < 1e-4
    with pytest.raises(ValueError):
        s.differences([(np.ones((1, 2)), 0)], 2)


def test_representative_collapse_prefers_previous():
    def entry(names):
        return {
            "score": 7,
            "plan": {
                "slots": {key: [] for key in names},
                "stitches": [[[names[0], 0], [names[1], 0], 0]],
            },
        }

    row = {"old": 2, "items": [entry("ab"), entry("abc"), entry("dc")]}
    ids, _ = s.representatives(row)
    assert ids == [2, 1]


def test_layout_to_competition():
    plan = {
        "slots": {"a": ["line"], "b": ["line"]},
        "stitches": [[["a", 0], ["b", 0], 1]],
        "operations": [["gather", 0, 1.2]],
    }
    e = s.from_plan(plan)
    assert e["total", 0] == (2, 1)
    assert e["roles", ("a", "b")] == (3,)
