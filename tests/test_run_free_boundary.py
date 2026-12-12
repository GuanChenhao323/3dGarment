import pytest
import run_free_boundary as r


def test_absent(monkeypatch):
    monkeypatch.setattr(r, "interval", lambda d: [(0, 0, 0)] * d.shape[1])
    d = {"rank": 1, "unseen": 0, "status": "limit"}
    archive = dict.fromkeys(r.KEYS, 0)
    archive["generation_rejected"] = 1
    old = {**d, "visual_program": archive}
    fixed = r.fixed(1, d, d, d, old, old, None)
    full = r.finish(1, d, d, fixed, None)
    for v, flag, n in ((fixed, False, 16), (full, True, 14)):
        table, contrasts = r.summarize([v], flag)
        assert len(table) == n
        assert all(t["n"] == t["generation_rejected"] == 1 for t in table)
        assert all(t["tied"] == 1 for t in contrasts)
    fixed["equal"]["generation_rejected"] = 0
    with pytest.raises(ValueError):
        r.summarize([fixed])


def test_rejection_accounting():
    stats, q = r.assess(None, r.attempt(None, None, True, False), None, None, None)
    assert not stats["valid"] and stats["relation_rejected"] == 1 and q is None
