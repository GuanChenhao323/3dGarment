from fractions import Fraction

from audit_metric_evidence import exact, holm


def test_small_tails():
    assert exact(0, 0) == exact(1, 0) == exact(4, 4) == 1
    assert exact(0, 6) == exact(6, 0) == Fraction(1, 32)
    assert exact(9, 2) == Fraction(134, 2048)


def test_step_down():
    p = [Fraction(x, 100) for x in [4, 1, 4, 89]]
    assert holm(p) == [Fraction(x, 100) for x in [12, 4, 12, 89]]
