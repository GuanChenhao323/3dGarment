import pytest

from experiments.structure import predict_graph_reserve as r


def test_named_graph_by_permutation_multiplicity_and_loops():
    a = (("a", ("a", "a", "b", "b")), ("b", ("a", "a")), ("c", ()))
    b = (("s", ()), ("t", ("u", "u")), ("u", ("t", "t", "u", "u")))
    c = (("s", ()), ("t", ("u",)), ("u", ("t", "u", "u")))
    d = (("t", ("u", "u")), ("u", ("t", "t", "u", "u")))
    reg = r.Registry([a])
    entries = reg.describe([b, a, c, d])
    assert [v["novel"] for v in entries] == [0, 0, 1, 1]
    assert [v["class"] for v in entries] == [0, 0, 1, 2]
    with pytest.raises(ValueError, match="Unpaired"):
        reg.identity((("a", ("a",)),))


def test_quota_does_not_change_first():
    classes = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    def menu(novel):
        return r.select([{"class": k, "novel": int(k in novel)} for k in classes])

    z = menu({6, 7, 8})
    assert z == {
        "named": [0, 1, 2, 3],
        "anonymous": [0, 2, 3, 4],
        "reserve": [0, 2, 7, 8],
    }
    assert menu({0, 7, 8})["reserve"] == [0, 2, 3, 8]
    assert menu({8})["reserve"] == [0, 2, 3, 9]
    assert menu(set())["reserve"] == z["anonymous"]
    assert r.select([])["reserve"] == []


def test_novel_is_train_relative():
    raw = {
        ("a", ((1, "a", 1, 0, 0), (1, "a", -1, 0, 0))): [0, 1],
        ("b", ((1, "", 0, 0, 0),)): [1],
    }
    train = r.training(raw, 2)
    reg = r.Registry(train)
    assert len(reg.known) == 2
    assert all(not x["novel"] for x in reg.describe(train))
