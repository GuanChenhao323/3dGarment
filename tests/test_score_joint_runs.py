import json

import pytest
import score_joint_runs as q


def test_missing_kept(monkeypatch):
    monkeypatch.setattr(q, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    d = {"rank": 1, "status": "limit"}
    old = {"rank": 1, "unseen": 1, "plain": q.metrics(d, None, None)}
    item = {"drawings": [d], "beams": {}, "best": {}}
    x = q.evaluate(
        {"geometry_text": json.dumps({"meta": {}, "panels": [], "stitches": []})},
        d,
        item,
        old,
        None,
        None,
        False,
    )
    tab, tests, pools = q.summarize([x], False)
    assert all(r["tied"] == 1 for r in tests)
    assert all(r["n"] == 1 and not r["valid"] for r in tab)
    assert all(r["actions"] == r["any"] == 0 for r in pools)


def test_pool_consistency():
    raw = {"rank": 1, "status": "ok"}
    x = {
        "drawings": [raw, raw],
        "beams": {key: [0, 1] for key in q.MODES},
        "best": dict.fromkeys(q.MODES, 1),
        "logp": [0.0, 1.0],
        "actions": [[1], [2]],
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(q, "compatible", lambda a, b: True)
        q.validate(raw, x)
        x["beams"]["joint"] = [1]
        with pytest.raises(ValueError):
            q.validate(raw, x)
        x["beams"]["joint"] = [0, 1]
        x["best"]["joint"] = 0
        with pytest.raises(ValueError):
            q.validate(raw, x)
