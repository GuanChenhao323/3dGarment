import numpy as np

from experiments.structure.closure_localization import (
    best,
    credit,
    decision,
    optimize,
    support,
)


def entry(free, pred, bad=0):
    return {"free": (free, 0, 0), "predicted": (pred, bad, bad)}


def calc(table):
    chosen, allowed = support(table)
    return optimize([(table, chosen, allowed)], "predicted", "over")


def test_local_tied_map():
    v = calc([[[entry(0, 12, 1), entry(0, 15), entry(1, 1)]]])
    assert (v["fixed_bad"], v["lower"], v["optimistic"]) == (1, 15, 1)
    assert np.isinf(v["upper"])


def test_only_globally_tied_entries():
    table = [[[entry(1, 10)], [entry(0, 1)]], [[entry(8, 1)], [entry(1, 10)]]]
    v = calc(table)
    assert (v["fixed"], v["lower"], v["upper"], v["optimistic"]) == (20, 20, 20, 2)
    table[1][0] = [entry(2, 1)]
    v = calc(table)
    assert v["lower"] == 2 and v["upper"] == 20


def test_no_assignment_and_screens():
    assert np.isinf(best(np.array([[np.inf, 1.0], [np.inf, 1.0]]))[0])
    r = {"rms": 20, "cut": 0, "over": {"bad": 0, "lower": None}}
    assert credit(r, "over", 20) and not credit(r, "over", 10)
    assert not credit(r, "over", 0, "lower")
    assert not credit(None, "over", 0)
    assert not credit({**r, "cut": 1}, "over", 0)


def test_decision_rejects_tie_driven_improvement():
    rows = []
    for k, x, y in (("equal", 10, 12), ("shift", 8, 11), ("predicted", 12, 16)):
        for h, n in ((20, x), ("all", y)):
            rows.append(
                {
                    "group": "all",
                    "test": "over",
                    "mm": h,
                    "arm": k,
                    "tie_min": n,
                    "tie_max": n,
                    "joint_screen": n,
                }
            )
    assert decision(rows)["advance"]
    rows[0]["tie_max"] += 1
    assert not decision(rows)["advance"] and decision(rows)["fixed"]
