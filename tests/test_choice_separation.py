import numpy as np
import pytest
from choice_separation import audit, separate
from propose_bundle_graphs import Search


def test_convex_mixture_beats_each_weight_even_without_dominating_vertex():
    lo = np.array([2.0, 2.0])
    rivals = np.array([[0.0, 3.0], [3.0, 0.0]])
    x = separate(lo, rivals)
    assert x["excluded"] == 1
    assert np.allclose(x["weights"], [0.5, 0.5])
    assert np.allclose(x["slack"], [0.5, 0.5])
    for t in np.linspace(0, 1, 21):
        assert (rivals @ [t, 1 - t]).min() < lo @ [t, 1 - t]


def test_ties_and_small_margins_are_not_exclusions():
    for u in (1.0, 0.99999, 1.01):
        assert not separate(np.ones(2), np.array([[u, u]]))["excluded"]
    with pytest.raises(ValueError):
        separate(np.array([1.0, np.nan]), np.ones((1, 2)))


def test_required_extra_panel_is_dominated_in_both_coordinates():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    s = Search(
        keys,
        [
            [(), (1, 1, 0), (0, 1, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 1, 0),)],
            [(), ((1, 0, 1),)],
        ],
    )
    cost = np.array([4.0, 0.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 3.0])
    old = s.unpack(np.array([1, 3, 6, 7]), cost, cost)
    truth = ({"x": 3, "y": 3}, [(("x", 0), ("y", 1), 1)])
    r = audit(s, s.ind, truth, [cost], [old])
    assert r["whole"]["excluded"] and r["split"]["excluded"]
    assert r["whole"]["minima"][0]["cost"] == 8
    assert [z["cost"] for z in r["split"]["minima"]] == [4, 4]
