import score_free_runs as s
import score_visual_query as q


def test_reporting(monkeypatch):
    monkeypatch.setattr(q, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    v = q.metrics({"status": "limit"}, None, None)
    row = {"rank": 1, "unseen": 0, "plain": v, "blind": v, "image": v}
    t, e = s.report([row], False)
    assert [x["method"] for x in t[:3]] == ["plain", "blind", "image"]
    assert e[0]["method"] == "image" and e[0]["control"] == "blind"


def test_compatible():
    def drawing(n, flip):
        g = {
            "meta": {},
            "panels": [{"name": "a", "verts": [[]] * n, "edges": [[]] * n}],
            "stitches": [[["a", 0], ["a", 1], flip]],
        }
        return {"status": "ok", "geometry": g}

    assert s.compatible(drawing(3, 0), drawing(5, 0))
    assert not s.compatible(drawing(3, 0), drawing(4, 1))
    assert not s.compatible({"status": "limit"}, drawing(3, 0))
