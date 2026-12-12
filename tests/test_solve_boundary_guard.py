import pytest
from free_boundary_lengths import decode, restore
from solve_boundary_guard import STAGES, lengths, losses, ratios, refine, violations

from tests.test_free_boundary_lengths import sample


def test_scaled_ratio_for_different_chord_losses():
    a, b = ("a", 0), ("b", 1)
    v = {k: {a: 150.0, b: 100.0} for k in STAGES}
    v["mesh25"] = {a: 147.0, b: 99.0}
    x = ratios(v, ["gather", a, b, 1.5], "scaled")
    assert x[2] == pytest.approx((0.98 / 1.5, 0.99, 2.99))
    assert x[0] == pytest.approx((1 / 1.5, 1.0, 2.99))


def test_deployed_pass_keeps_original_budget():
    p, ops = sample()
    q, _ = decode(p, ops, turn=True, interior=False)
    v = lengths(q)
    v["mesh25"]["b", 0] += 2.0
    bad = violations(v, ops)
    assert losses(bad) == {("mesh25", 0)}
    for method in ("scaled", "fixed"):
        change = refine(p, q, ops, v, bad, method)
        assert change["status"] == "changed"
        after = violations(lengths(restore(p, **change["step"])), ops)
        assert not any(after.values())
