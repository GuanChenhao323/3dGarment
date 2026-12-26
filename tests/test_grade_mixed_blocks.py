from experiments.structure import grade_mixed_blocks as m


def test_votes_do_not_count_as_hits():
    scores = [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]]
    votes = [[4, 1, 1, 1], [4, 2, 0, 0], [4, 3, 2, 0]]
    r = m.measure(scores, votes, [(2, 2)] * 3, m.pred.choices(votes)["4"])
    assert (
        r["list"] == [1, 1, 0] and r["degree"] == [1, 0, 0] and r["count"] == [0, 0, 0]
    )
    assert r["new"] == r["degree_support"] == 1 and r["sewn_support"] == 0


def test_decisions_separate():
    t = {
        (g, k, 64, p): {"sewn": 4, "exact": 13}
        for g in ("all", "unseen", "novel")
        for k in ("first", *m.pred.BANKS)
        for p in m.POLICIES
    }
    t["novel", "profile", 64, "list"]["sewn"] = 11
    r = m.decision(t)
    assert r["rank_lists"] == 1 and r["draw"] == 0
    t["novel", "total", 64, "list"]["sewn"] = 11
    t["all", "profile", 64, "degree"]["sewn"] = 9
    t["novel", "profile", 64, "degree"]["sewn"] = 5
    r = m.decision(t)
    assert r["rank_lists"] == 0 and r["draw"] == 1
