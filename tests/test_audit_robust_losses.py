import pytest

from experiments.structure.audit_robust_losses import gap, level, rule


def test_strict_edge():
    assert level(1e-12) == "within_1e-8"
    assert level(0.01) == "within_0.01"
    assert level(0.01001) == "above_0.01"
    with pytest.raises(ValueError):
        level(0.0)


def test_denominator():
    a, b = ("P", 1), ("Q", 2)
    for kind, t in (("ease", 0.25), ("gather", 1.25)):
        rows = {rule.pair(a, b): (kind, a, b, t, 30)}
        assert gap(rows, [[kind, a, b, t + 0.125]]) == 0.0
        with pytest.raises(ValueError):
            gap(rows, [[kind, b, a, t]])
