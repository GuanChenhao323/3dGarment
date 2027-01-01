from experiments.structure.grade_one_gather import ARMS, apply, decide, passes, respond


def test_donor_and_rounding():
    a, b = ("s", 1), ("t", 4)
    ops = [["gather", 1, 1.3]]
    truth = {(a, b): ("gather", b, 1.355, 180)}
    q = {"query": 0}
    assert respond(q, [(a, b, 0)], ops, truth) == 1.36
    assert respond(q, [(b, a, 0)], ops, truth) is None
    assert respond(q, [(a, b, 0)], ops, {}) is None
    assert respond(q, [(a, b, 0)], ops, {(a, b): ("ease", b, 0.2, 180)}) is None
    assert passes([(a, b, 0)], ops, truth) == set()
    assert passes([(a, b, 0)], [["gather", 1, 1.36]], truth) == {0}


def test_only_the_frozen_recipients_change():
    ops = [["gather", 0, 1.2], ["gather", 1, 1.3], ["gather", 1, 1.4], 0]
    q = {"query": 1, "all": [0, 1, 2], "tied": [1, 2]}
    for k, n in zip(ARMS, [0, 1, 2, 3, 2], strict=True):
        assert apply(q, ops, None, k) == ops
        out = apply(q, ops, 1.62, k)
        assert sum(a != b for a, b in zip(ops, out, strict=True)) == n
        assert all(not a or a[:2] == b[:2] for a, b in zip(ops, out, strict=True))
    assert apply(q, ops, 1.62, "constant")[1][2] == 1.5
    assert ops[1][2] == 1.3


def test_decision_uses_whole_designs_and_unqueried_hits():
    d = {k: {"named": 12, "signed": 20, "exact": 12, "other_hits": 90} for k in ARMS}
    d["tied"]["named"] = 17
    d["all"]["named"] = 18
    d["all"]["other_hits"] = 89
    assert decide(d) == {"advance": 1, "prefer_all": 0}
    d["tied"]["exact"] = 11
    assert not decide(d)["advance"]
