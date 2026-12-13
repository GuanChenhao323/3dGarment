import pytest
from replay_declared_receiver import STEPS, compareops, policies


def test_unmatched_is_preserved_and_reversed_donor_needs_role_change():
    a, b, c, d, e, f = (["p", i] for i in range(6))
    orig = [["gather", a, b, 1.5], ["gather", c, d, 1.6], ["gather", e, f, 1.7]]
    ref = [["gather", b, a, 1.2], ["gather", c, d, 1.4]]
    p = policies(orig, ref)
    assert p["amount"] == [orig[0], ref[1], orig[2]]
    assert p["gather"] == p["declared"] == ref + [orig[2]]
    assert p["independent"] == orig
    assert not compareops(orig[0], ref[0])


def test_ease_only_enters_at_declaration():
    a, b, c, d = (["p", i] for i in range(4))
    ops = [["gather", b, a, 1.2], ["seam_equal", d, c]]
    ref = [["ease", a, b, 0.05], ["seam_equal", c, d]]
    p = policies(ops, ref)
    assert p["amount"] == ops
    assert p["gather"][0][0] == "seam_equal" and p["declared"][0] == ref[0]
    assert all(compareops(p[m][1], ref[1]) for m in STEPS)
    with pytest.raises(ValueError):
        policies(ops[:1], ref)
    with pytest.raises(ValueError):
        policies(ops, ref + ref)
