from itertools import product

from break_redraft_ties import decide
from select_redraft_controls import select


def test_policy_independent_choice_matches_previous():
    for a, b, x, y in product(range(3), range(3), range(3), range(3)):
        g = {"usable": bool(a), "accepted": a == 2, "motion": x}
        p = {"usable": bool(b), "accepted": b == 2, "motion": y}
        z = decide({"G": g, "P": p, "E": p})["choices"]
        assert select(g, p) == (z["native_min"] != "G") == (z["lookup_min"] != "G")
