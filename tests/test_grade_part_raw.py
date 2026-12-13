import pytest
from grade_part_raw import SLOTS, raw, reconcile


def test_rejection():
    assert sum(raw({"status": "limit"}, None, None).values()) == 0
    with pytest.raises(ValueError):
        raw({"status": "unknown"}, None, None)


def test_reconcile():
    r = {"rank": 1, "input": "a", **{k: {"over": 0} for k in SLOTS}}
    post = {
        "rank": 1,
        "input": "a",
        "unseen": 1,
        "scores": {k: {"raw": {"over": 0}} for k in SLOTS},
    }
    reconcile(r, post)
    assert r["unseen"] == 1
    post["scores"]["sum"]["raw"]["over"] = 2
    with pytest.raises(ValueError):
        reconcile(r, post)
