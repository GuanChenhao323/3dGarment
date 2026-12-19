import numpy as np
from audit_panel_star_limits import bounds, group, level, maximum


def test_neighbor_multiplicity_and_distinct_centers():
    eq = ("seam_equal", True, None, None)
    assert level({"b": [eq, eq]}, {"a": [eq], "c": [eq]}) == 1
    assert level({None: [eq]}, {"a": [eq]}) == 1
    assert level({"b": [eq]}, {"a": [eq, eq]}) == 0
    assert level({"b": [eq, eq]}, {"a": [eq, eq]}) == 3
    assert len(maximum(np.array([[1, 0], [1, 0]]))) == 1
    assert len(maximum(np.array([[1, 1], [1, 0]]))) == 2


def test_relative_donor_and_reassignment():
    p = group(
        [("p", "q", "ease", "p", 0.1, None), ("p", "p", "gather", "p", 1.3, None)]
    )
    r = group([("q", "p", "ease", "p", 0.1, 100), ("p", "p", "gather", "p", 1.3, 100)])
    assert level(p["p"], r["p"]) == 3
    r["p"]["q"][0] = ("ease", False, 0.1, 100)
    assert level(p["p"], r["p"]) == 2
    result = bounds(
        p,
        r,
        {"all": ["p", "q"]},
        {"initial": [], "requests": [], "stable": [], "passed": []},
        {},
    )
    assert result["all"]["counts"]["structure"] == 2
    assert result["all"]["counts"]["commands"] == 1


def test_non_greedy_parallel_matches():
    a = [("gather", True, x, None) for x in (1.23, 1.21)]
    b = [("gather", True, x, 200) for x in (1.22, 1.24)]
    assert level({"p": a}, {"q": b}) == 3
    assert level({"p": a}, {"q": b[::-1]}) == 3
