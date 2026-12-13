from free_boundary_lengths import restore
from grade_seam_trade import costs, measure
from redistribute_seam_error import extend

from tests.test_free_boundary_lengths import sample


def test_excess():
    v = costs([1, 8, 6, 7], [2, 2, 17, 9])
    assert v == {
        "worse": 2,
        "added_um": 13000,
        "saved_um": 5000,
        "old_um": 12000,
        "new_um": 20000,
        "max_add_um": 11000,
    }
    assert not any(costs([], []).values())


def test_reference_report():
    p, t = sample()
    ev = {"status": "ok", "step": {"factor": 0.0, "solution": None}}
    row = extend(p, t, ev)
    q = restore(p, **row["event"]["step"])
    v, c = measure(p, t, t, [[0, 1], [1, 0]], p, q, row)
    assert v["ref_won"] == v["gain"] == 2
    assert v["recover"] == 1 and c["ref"]["saved_um"] == 54000
