from experiments.structure import grade_ring_cross as g


def test_available_and_unavailable_changes():
    correct = {"first_exact": 1, "support": 1}
    for v, key in ((0, "gain_new"), (1, "gain_kept")):
        miss = {"first_exact": 0, "support": v}
        e = g.effects(miss, correct)
        assert sum(e.values()) == e[key] == 1
        d = g.effects(correct, miss)
        assert sum(d.values()) == d["loss_kept" if v else "loss_removed"] == 1
    assert not any(g.effects(correct, correct).values())


def test_diagonal_does_not_substitute_for_primary():
    a = {
        "plain_old": {"first_exact": 192, "first_amount": 80},
        "old_old": {"first_exact": 187, "first_amount": 75},
    }
    b = {"plain_old": {"support": 15, "first_exact": 1}, "old_old": {"first_exact": 1}}
    assert g.gate(a, b)
    a["plain_old"]["first_amount"] = 79
    assert not g.gate(a, b)
