import pytest
import score_gather_distribution as g


def test_gc_masks(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda x: [(int(x.sum()), 0, 0)])
    r = {
        "labels": ["mode", "other", "ordinary"],
        "bad": {"band": [0], "median": [1, 2], "program": [0, 1], "modal_program": [1]},
        "amounts": [[1, 180, 1.5, [1.4, 1.1, 1.47, 1.51]]],
    }
    v = g.contrast([r], "gather", "band", "median")
    assert v["fixed"] == v["harmed"] == 1 and v["matched"] == 2 and not v["ppm"]
    a = g.amounts([r])
    assert a[3]["within"] == 1 and a[2]["within"] == 0 and a[3]["solved"] == 1
    assert a[4]["matched"] == 0


def test_no_changes(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    d = {"rank": 1, "status": "limit"}
    s = {"rank": 1, "labels": [], "bad": {}, "unseen": 0}
    for m in g.ARMS[:3]:
        s[m] = dict.fromkeys(g.KEYS + g.EXTRA, 0)
        s[m]["generation_rejected"] = 1
        s["bad"][m] = []
    draw = dict(d, choices=[], paths={})
    row = g.evaluate(d, d, d, s, draw, None, None)
    tables = g.tables([row])
    assert len(tables["summary"]) == 10 and all(
        x["generation_rejected"] == 1 for x in tables["summary"]
    )
    assert all(x["tied"] == 1 for x in tables["contrasts"])
    with pytest.raises(ValueError):
        g.evaluate(d, d, d, s, dict(draw, rank=4), None, None)
