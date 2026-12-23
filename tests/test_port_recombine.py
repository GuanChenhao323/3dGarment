import pytest

from experiments.structure import port_recombine as x


def test_complementary_candidates_and_isolated_panel():
    a = {"a": (("b", 1, 1, 2),), "b": (("a", 1, 1, 2),), "i": ()}
    b = {"c": (("c", -1, 1, 1), ("c", 1, 1, 1)), "i": ()}
    target = {"x": ["y"], "y": ["x"], "z": ["z", "z"], "w": []}
    z = x.evaluate([a, b], target, 0)
    assert z["full"] == z["relaxed"] == z["profile_bound"] == 1
    assert z["full_graphs"] == 3 and not z["both_counts"]
    assert x.evaluate([a, b], {**target, "u": []}, 0)["missing"] == 1
    with pytest.raises(ValueError, match="reciprocity"):
        x.graph({"x": ["x"]})


def test_reciprocal_roles_and_search_cap():
    a = {"a": (("b", 1, 1, 2),), "b": (("a", 1, 1, 1),)}
    dom = x.options([a], False)
    assert len(x.enumerate_assignments(dom)[0]) == 0
    assert len(x.enumerate_assignments(x.options([a], True))[0]) == 1
    assert not x.enumerate_assignments(dom, 0)[2]
