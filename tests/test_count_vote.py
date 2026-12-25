from experiments.structure import count_vote as m


def test_ties():
    assert m.vote([8, 3, 5], [2] * 9)["pick"] == 0
    assert m.vote([8, 3, 5], [3, 5] * 4 + [6])["pick"] == 1
    p = m.vote([2, 6, 6, 1], [6] * 7 + [2, 2])
    assert p == {"pick": 1, "support": [2, 7, 7, 0], "counts": [2, 6, 6, 1]}


def test_displaced_witness():
    miss = dict.fromkeys(m.prior.METRICS, 0)
    hit = dict.fromkeys(m.prior.METRICS, 1)
    g = {"scores": hit, "counts": [5, 6, 6], "items": [miss, miss, hit]}
    a = m.summarize(g, m.vote(g["counts"], [6] * 9))
    assert a["supported"] == a["within"] == 1 and a["sewn"] == 0
    b = m.summarize(g, m.vote(g["counts"], [5] * 9))
    assert b["supported"] == b["within"] == 0 and b["available"] == 1


def test_gate():
    s = {
        (g, k): {"sewn": 30 + 5 * int(k == "distinct"), "program": 10}
        for k in m.ARMS
        for g in ("all", "unseen")
    }
    assert m.decision(s, {})["advance"]
    s["all", "first"]["program"] = 11
    assert not m.decision(s, {})["advance"]
