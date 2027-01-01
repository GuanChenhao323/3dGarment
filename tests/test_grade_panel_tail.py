from experiments.structure.grade_panel_tail import decision, transitions


def test_loss_assignment_is_exclusive():
    fields = ["oriented", "kind", "directed", "full"]
    full = dict.fromkeys(fields, 1)
    for j, m in enumerate(fields):
        row = {k: int(i < j) for i, k in enumerate(fields)}
        assert transitions(row, full) == "loss_" + m
        assert transitions(full, row) == "gain_" + m
        assert transitions(row, row) == "tie"


def test_replication_requires_more_than_unseen_orders():
    tab = {
        (g, k): {"oriented": 5, "full": 2}
        for g in ("all", "unseen", "novel")
        for k in ("incident", "permuted", "height")
    }
    tab["unseen", "incident"]["oriented"] = 9
    assert not decision(tab)["replicate"]
    tab["novel", "incident"]["oriented"] = 6
    assert decision(tab)["replicate"]
    tab["all", "incident"]["full"] = 1
    assert not decision(tab)["replicate"]
