from experiments.structure import grade_composition as g


def test_multigraph_exposure():
    s = '[[["a"],1],[["b"],1],[["a","a"],1],[["a","b"],3]]'
    check = g.Exposure([s])
    assert check.test(s) == "named"
    assert check.test(s.replace("a", "x")) == "renamed"
    assert check.test(s.replace("3", "2")) == "absent"
    assert check.test(s.replace('[["a","a"],1],', "")) == "absent"
    assert check.test(s[:-1] + ',[["c"],1]]') == "absent"


def test_counts_not_enough():
    scores = {
        (g1, k): {"oriented": 6, "named": 10} for g1 in ("all", "novel") for k in g.ARMS
    }
    assert not g.decision(scores)["advance"]
    scores["novel", "aligned"]["oriented"] = 9
    assert g.decision(scores)["advance"]
    scores["all", "aligned"]["named"] = 9
    assert not g.decision(scores)["advance"]
