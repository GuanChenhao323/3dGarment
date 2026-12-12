import audit_gather_conflicts as g
import pytest


def test_preserve_direction():
    a = ["gather", ["a", 1], ["b", 2], 1.2]
    b = ["gather", ["b", 2], ["a", 1], 1.2]
    assert g.merge([a], [a, b]) == [a, b]
    d = {"rank": 1, "status": "limit"}
    assert g.case(d, d, None, dict(d, rejected=1)) == []
    with pytest.raises(ValueError):
        g.case(d, d, None, dict(d, rejected=0))


def test_scopes():
    a = {
        "kind": "other",
        "scope": "all",
        "ids": [1, 2],
        "closed": 0,
        "backtracked": 1,
        "full": 0,
    }
    for k in g.POLICIES:
        a[k] = {"inside": 1, "clean": int(k != "both")}
    rows = g.summarize([[], [a]])
    assert len(rows) == 12 and rows[-1]["covered"] == 0 and rows[-2]["covered"] == 2
    assert rows[-2]["n"] == 1 and rows[-4]["n"] == 0
