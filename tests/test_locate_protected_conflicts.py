from locate_protected_conflicts import investigate, kind

from tests.test_free_boundary_lengths import sample


def test_ordered_amount():
    t = ["gather", ("b", 0), ("a", 0), 1.3]
    assert kind(t, [*t[:3], 1.4]) == "amount"
    assert kind(t, ["gather", t[2], t[1], 1.3]) == "side"
    assert kind(t, ["seam_equal", t[1], t[2]]) == "missed_gather"


def test_satisfied_wrong_type():
    p, ops = sample()
    t = ["gather", ("b", 0), ("a", 0), 1.3]
    r = investigate(p, p, ops, [t, ops[1]], 0)
    assert r["reason"] == "direct" and r["items"][0]["kind"] == "extra_gather"
