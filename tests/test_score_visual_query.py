import pytest
import score_visual_query as s


def test_topology_and_flip():
    g = {
        "meta": {},
        "panels": [
            {"name": str(i), "verts": [[], [], []], "edges": [[], [], []]}
            for i in range(2)
        ],
        "stitches": [[["0", 1], ["1", 2], 1]],
    }
    truth = s.structure(g)
    v = s.metrics({"status": "ok", "geometry": g}, truth, set())
    assert v["exact"] == v["novel"] == 1
    g["stitches"][0][2] = 0
    v = s.metrics({"status": "ok", "geometry": g}, truth, set())
    assert v["exact"] == 0 and v["multiset"] == 1


def test_limit_kept(monkeypatch):
    monkeypatch.setattr(s, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    y = s.metrics({"status": "limit"}, None, None)
    r = dict(rank=1, unseen=1, **{m: dict(y) for m in s.ARMS})
    t, c = s.summarize([r], False)
    assert all(v["n"] == v["limit"] == 1 for v in t)
    assert all(v["tied"] == 1 for v in c)
    r["plain"]["valid"] = 1
    with pytest.raises(ValueError):
        s.summarize([r], False)
