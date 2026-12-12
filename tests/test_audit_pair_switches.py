import pytest
from audit_pair_switches import POLICIES, replace, summary


def test_edits_are_disjoint():
    a, b, c, d, e, f = [(x, 0) for x in "abcdef"]
    ops = [["ease", a, b, 0.1], ["ease", c, d, 0.1], ["gather", f, e, 1.5]]
    refs = [["seam_equal", a, b], ["ease", c, d, 0.07], ["gather", e, f, 1.6]]
    for i, m in enumerate(("wrong_kind", "amount", "wrong_side")):
        changed = replace(ops, refs, m)
        assert changed[i] == refs[i]
        assert all(changed[j] == ops[j] for j in range(3) if j != i)
    assert replace(ops, refs, "all_errors") == refs
    assert replace(ops, refs, "no_ease") == [refs[0], ["seam_equal", c, d], ops[2]]
    with pytest.raises(ValueError):
        replace(ops, refs[1:], "amount")


def test_different_denominators():
    x = {
        "change": "lost",
        "stratum": "ease",
        "edits": {"amount": 4},
        "reasons": ["amount", "amount", "margin"],
        "checks": {k: {"verified": int(k == "amount")} for k in POLICIES},
    }
    rows = summary([x])
    assert rows[4]["any_amount"] == 1 and rows[4]["bad_amount"] == 2
    assert rows[6]["verified_amount"] == 1 and not rows[7]["n"]
