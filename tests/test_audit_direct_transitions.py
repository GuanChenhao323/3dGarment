import pytest
from audit_direct_transitions import count_ops, flags


def test_changes_count_both_gains_and_regressions():
    ops = [["gather"], ["ease"], ["seam_equal"]]
    r = count_ops(ops, {0, 2}, {1, 2})
    assert r["gather_fixed"] == r["ease_harmed"] == r["seam_equal_both"] == 1
    with pytest.raises(ValueError):
        count_ops(ops, {3}, set())


def test_address_gate_requires_both_rematches():
    a = {
        "complete": 1,
        "t2": 1,
        "strict": 1,
        "verified": 1,
        "lost": 0,
        "reassigned": 0,
        "fixed_after": 0,
        "over": 0,
    }
    tr = {"ops": [], "correspondence": [1]}
    diag = {k: {"feasible": 1} for k in ("paired", "direct")}

    def stable(b, initial):
        return flags(a, b, tr, {"initial": initial}, diag)["stable_complete"]

    assert stable(a, tr)
    assert not stable(a, {**tr, "correspondence": [2]})
    assert not stable({**a, "lost": 1}, tr)
    assert not stable({**a, "reassigned": 1}, tr)
