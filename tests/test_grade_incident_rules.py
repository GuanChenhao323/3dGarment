import pytest
from grade_incident_rules import local_counts


def test_conflict_attribution():
    a, b, c, d = ["a", 0], ["b", 1], ["c", 2], ["d", 3]
    truth = [["gather", a, b, 1.4], ["gather", c, d, 1.4]]
    pred = [["gather", d, c, 1.4], ["gather", a, b, 1.6]]
    boxes = [((120, 160), (90, 110))] * 2
    counts = local_counts(truth, pred, boxes)
    assert counts["possible"] == counts["conflict"] == 2
    assert (
        counts["right"]
        == counts["reversed"]
        == counts["role_block"]
        == counts["amount_block"]
        == 1
    )
    with pytest.raises(ValueError):
        local_counts(truth, pred + pred, boxes)
    failed = local_counts(truth, pred, [((20, 21), (90, 110))] * 2)
    assert failed["possible"] == failed["conflict"] == 0


def test_ignore_unmatched():
    a, b, c, d = ["a", 0], ["b", 1], ["c", 2], ["d", 3]
    r = local_counts(
        [["seam_equal", a, b]],
        [["gather", a, b, 1.5], ["gather", c, d, 1.2]],
        [((95, 103), (95, 103))],
    )
    assert r["extra"] == r["proposed"] == r["role_block"] == 1
    assert r["targets"] == 0
