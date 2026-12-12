from fractions import Fraction

from audit_bounded_gathers import sign_flip, summarize


def test_joint_flips():
    assert sign_flip([0, 0]) == 1
    assert sign_flip([1] * 4) == Fraction(1, 8)
    assert sign_flip([4]) == 1
    assert sign_flip([3, -1, 1]) == Fraction(3, 4)
    assert sign_flip([3, -3]) == 1


def test_topology_concentration():
    v = {
        "cluster": 1,
        "program": 1,
        "measured": 1,
        "equal": 0,
        "exact": 1,
        "gather": 1,
        "unseen": 0,
        "bad": {"program": [], "measured": [], "equal": ["gather", "gather"]},
    }
    tab, ev = summarize([v, v, dict(v, cluster=2)])
    assert tab[0]["without_largest"] == 1
    assert tab[0]["cluster_p_ppm"] == 500000
    assert ev[0]["only_gather_failure"] == 3 and ev[0]["gather"] == 6
    assert ev[1]["n"] == ev[4]["n"] == 0
