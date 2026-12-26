from experiments.structure import grade_height_routing as m


def test_gates():
    t = {(g, k): {"oriented": 1, "named": 1} for g in m.SUPPORT for k in m.ARMS}
    assert m.decision(t)["draw"] == 0
    t["all", "height"]["oriented"] = 6
    t["novel", "height"]["oriented"] = 2
    assert m.decision(t)["draw"] == 1
    t["all", "regional"]["named"] = 2
    assert m.decision(t)["draw"] == 0
    t["all", "height"]["named"] = 2
    t["all", "shift"]["oriented"] = 2
    assert m.decision(t)["draw"] == 0


def test_rejection_counts():
    target = ({0: 3, 1: 3}, [((0, 1), (1, 0), 0)])
    truth = {(("a", 1), ("b", 0)): ("seam_equal", None, 1.0, 100)}
    r = m.grade({"failure": "rejected"}, target, truth)
    assert r["failed"] == r["missing"] == r["target"] == 1
    assert r["wrong"] == r["hits"] == r["named"] == r["oriented"] == 0
