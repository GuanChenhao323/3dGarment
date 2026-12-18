import pytest
from paired_stitch_reach import DIAG, edits, identity, summarize


def test_deleting_surplus_can_pass_without_new_joins():
    row = edits({1, 2, 3}, {1, 3}, {3})
    assert (
        row["remove_only"]
        and not row["added"]
        and row["old_block"]
        and not row["new_block"]
    )
    assert edits({1}, {1, 2}, set())["add_only"]
    with pytest.raises(ValueError):
        edits({1, 2}, {2, 3}, {1})


def test_reassignment_obstructions_overlap():
    row = edits({1, 2}, {2, 3}, {2, 3})
    assert row["old_block"] == row["new_block"] == row["both"] == row["mixed"] == 1
    assert row["deleted"] == row["added"] == 1
    with pytest.raises(ValueError):
        edits({1}, {1}, set())


def test_equality_only_is_symmetric():
    a, b = ["a", 1], ["b", 2]
    assert identity([["seam_equal", a, b]]) == identity([["seam_equal", b, a]])
    assert identity([["gather", a, b, 1.2]]) != identity([["gather", b, a, 1.2]])


def test_failures_and_unresolved_search_remain_distinct():
    trial = {"status": "unknown", **dict.fromkeys(DIAG, 0)}
    r = {"stage": "panel_assignment", "fixed": None, "panels": trial, "cycle": trial}
    rows = [
        {
            "unseen": i < 111,
            "arms": {"geometry": r, "program": dict(r, stage="rejected")},
        }
        for i in range(500)
    ]
    t = summarize(rows)
    assert [x["incomplete"] for x in t["reach8_inventory.csv"]] == [500, 0, 111, 0]
    z = t["reach8_searches.csv"][0]
    assert z["search_unknown"] == 500 and z["unknown"] == z["excluded"] == 0
    with pytest.raises(ValueError):
        summarize(rows[:-1])
