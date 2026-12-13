from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from panel_interfaces import proposals
from panel_quota import allocate, counts, reserves


def test_multiple_counts():
    # Each end can contribute its own internal seam.
    a = [OPEN, OPEN, CLOSE, FREE, NEXT, CLOSE, FREE, FREE, END]
    b = [OPEN, FREE, FREE, NEXT, CLOSE, OPEN, CLOSE, FREE, END]
    local = proposals([a, b])["local"]
    old, new, n = allocate([a, b], local)
    assert old == local and not new and n == 2
    assert {counts(r["actions"]) for r in reserves([a, b])} == {(2, 1), (2, 3)}


def test_quota_preserves_budget(monkeypatch):
    a = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    b = [OPEN, OPEN, CLOSE, NEXT, CLOSE, FREE, FREE, END]
    c = [OPEN, FREE, FREE, NEXT, CLOSE, OPEN, FREE, NEXT, CLOSE, FREE, FREE, END]
    x, y, z = [{"actions": t} for t in (a, b, c)]
    monkeypatch.setattr("panel_quota.CAP", 2)
    monkeypatch.setattr("panel_quota.reserves", lambda _: [y, z])
    keep, extra, n = allocate([a], [x, y])
    assert keep == [y] and extra == [z] and n == 2
