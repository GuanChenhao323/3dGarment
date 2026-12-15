"""Check the two-source projection and its no-regression condition on competing rules."""

import pytest
from score_coupled_images import displacement
from score_stitch_program import parse_output
from solve_local_seam_graph import residual, solve_local
from solve_stitch_alternatives import solve
from trace_paired_policy_disagreement import OUTCOMES, category, event

from sewable.gen.stitch_program import targets
from tests.test_stitch_program import record


def test_single_policy():
    p, a, _ = parse_output(targets(record())["program"], "program")
    q = solve(p, a, a)
    assert 0 < displacement(p, q) <= 10.00001
    assert displacement(q, solve_local(p, a)) < 1e-8
    with pytest.raises(ValueError):
        solve(p, a, a[::-1])


def test_guard_competing_request():
    p, a, _ = parse_output(targets(record())["program"], "program")
    b = [["seam_equal", *op[1:3]] for op in a]
    for u, v in ((a, b), (b, a)):
        q = solve(p, u, v)
        assert displacement(p, q) <= 10.00001
        assert all(residual(q, op) <= 3 for op in a + b if residual(p, op) <= 3)
        assert residual(q, a[-1]) > 3
    assert residual(solve_local(p, a), b[-1]) > 3


def test_changed_request_and_transition_accounting():
    _, a, _ = parse_output(targets(record())["program"], "program")
    assert category(a[1], a[1]) == "same"
    assert category(a[1], a[2]) == "type"
    assert category(a[2], [*a[2][:3], 1.5]) == "value"
    assert category(a[2], ["gather", a[2][2], a[2][1], 1.25]) == "donor"
    v = dict(zip(OUTCOMES, event(1, 1, 0, 0, 1), strict=True))
    assert v["emit_harm"] == v["proc_only"] == v["emit_correct"] == 1
    assert not v["proc_harm"] and not v["emit_fix"]
