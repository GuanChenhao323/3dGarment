import numpy as np

from experiments.structure.grade_panel_retention import FIELDS, decide, vector


def test_rejection_and_restore():
    assert not vector(None, "own").any()
    r = {
        "raw": dict.fromkeys(FIELDS, 0),
        "projected": dict.fromkeys(FIELDS, 1),
        "use_raw": {"nearest": 1, "assignment": 0, "own": 0},
    }
    np.testing.assert_array_equal(vector(r, "nearest"), vector(r, "raw"))
    np.testing.assert_array_equal(vector(r, "assignment"), vector(r, "projected"))


def test_retain_endpoints_besides_f1():
    base = {
        "gain_ppm": 0,
        "lo": 0,
        "t2": 2,
        "verified": 2,
        "joint": 2,
        "cut": 5,
        "own": 2,
    }
    candidate = dict(base, gain_ppm=3000, lo=1)
    idx = {
        ("program", "assignment"): candidate,
        ("program", "projected"): base,
        ("program", "own"): base,
        ("geometry", "assignment"): base,
    }
    assert decide(idx, "assignment") == 1
    for k, v in (("lo", 0), ("gain_ppm", 2999), ("cut", 6), ("own", 1), ("joint", 1)):
        assert not decide(
            {**idx, ("program", "assignment"): {**candidate, k: v}}, "assignment"
        )
