import check_shared_success as c


def test_counts():
    assert c.counts(1, 1, 1, 0, {"gather"})["exact_verified"] == 0
    assert c.counts(1, 1, 1, 0, {"gather"})["non_equal"] == 1
    assert c.counts(1, 1, 0, 1, {"gather"})["gather"] == 0
    assert c.counts(1, 1, 1, 1, {"seam_equal"})["plain"] == 1


def test_skip_only_when_impossible(monkeypatch):
    monkeypatch.setattr(c, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    r = {"rank": 1, "unseen": 1}
    s = {**r, **{m: {"cut_directed": 0} for m in c.MODES}}
    row = c.check(1, r, r, s, None)
    table = c.summarize([row])
    assert len(table) == 56 and all(
        t["n"] == 1 and t["tied"] == 1 and t["program"] == 0 for t in table
    )
