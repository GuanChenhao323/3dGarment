from free_boundary_lengths import decode
from grade_gather_regret import compare, observe

from tests.test_free_boundary_lengths import sample


def test_frozen_request_vs_realized_gain():
    p, _ = sample()
    t = [["gather", ("b", 0), ("a", 0), 1.6]]
    q, _ = decode(p, t, turn=True, interior=True)
    old = observe(p, p, t, t)
    a = compare(p, q, t, t, set(), old)
    assert a["ref_gain"] == a["solved"] == a["request"] == a["nonmodal_gain"] == 1
    b = compare(p, None, t, t, set(), old)
    assert b["request"] == b["eligible"] == 1 and b["solved"] == b["valid_donors"] == 0
