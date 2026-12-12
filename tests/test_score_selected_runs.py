import pytest
import score_selected_runs as q


def test_rejected_and_out_of_beam(monkeypatch):
    monkeypatch.setattr(q, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    z = dict.fromkeys(q.COLS, 0)
    v = {
        "rank": 1,
        "unseen": 0,
        "plain": z,
        "joint": z,
        "scores": [z],
        "selected": {"joint": 0},
        "pool": {"joint": {"any": 0}},
    }
    d = {"rank": 1, "beams": {}}
    picks = {"rank": 1, "picks": dict.fromkeys(q.MODES, 0), "supported": 0}
    r = q.replay(d, v, picks, None)
    tab, e = q.summarize([r])
    assert all(t["n"] == 1 and t["exact"] == 0 for t in tab)
    assert all(x["tied"] == 1 for x in e)
    picks["picks"]["prior"] = 2
    with pytest.raises(ValueError):
        q.replay(d, v, picks, None)
