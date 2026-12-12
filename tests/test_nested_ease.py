import nested_ease as n
import pytest

from sewable.check.seamline import seam_line_residual as err


def test_containment():
    for x, y in ((97, 100), (103, 100), (12, 14), (70, 70)):
        for r in (0, 0.1, 1.0):
            assert err("ease", x, y, r) <= err("seam_equal", x, y)
            assert err("ease", y, x, r) <= err("seam_equal", x, y)
    assert err("gather", 100, 100, 1.5) > 3


def test_selection(monkeypatch):
    a, b = ("a", 0), ("b", 1)
    ops = [["ease", b, a, 0.2]]
    soft = {"status": "ok", "step": {}}
    equal = {"status": "ok", "step": {"factor": 1}}
    monkeypatch.setattr(n, "materialize", lambda *a, **k: None)
    monkeypatch.setattr(n, "failures", lambda q: False)
    monkeypatch.setattr(n, "residual", lambda q, t: 2)
    assert n.choose(None, ops, soft, equal, {}) == (equal, True, "equal")
    monkeypatch.setattr(n, "failures", lambda q: True)
    assert not n.choose(None, ops, soft, equal, {})[1]
    monkeypatch.setattr(n, "failures", lambda q: False)
    monkeypatch.setattr(n, "residual", lambda q, t: 3.01)
    assert not n.choose(None, ops, soft, equal, {})[1]
    gather = ["gather", b, a, 1.5]
    assert n.harden([gather]) == [gather]
    assert n.choose(None, [gather], soft, equal, {}) == (soft, False, "soft")


def test_keep_denominator(monkeypatch):
    monkeypatch.setattr(n, "interval", lambda d: [(0, 0, 0)] * d.shape[1])
    d = {"rank": 1, "status": "limit", "unseen": 1}
    item = n.evaluate(1, d, d, d, d, d, None, False)
    table, diffs = n.summarize([{"rank": 1, "unseen": 1, "joint": item, "plain": item}])
    assert len(table) == 32 and len(diffs) == 320
    assert all(x["generation_rejected"] == 1 for x in table)
    item["program"]["adaptive"]["valid"] = 1
    with pytest.raises(ValueError):
        n.summarize([{"rank": 1, "unseen": 1, "joint": item, "plain": item}])
