from math import isclose

from run_ratio_bounds import feasible, interval

from sewable.check.seamline import seam_line_residual


def test_switch_and_boundaries():
    for kind, r in (("seam_equal", None), ("ease", 0.08), ("gather", 1.6)):
        for a, b in ((24, 120), (112, 15), (1, 2), (80, 100)):
            lo, hi = interval(a, b, kind, 0, r, 0.8)
            u, v = interval(b, a, kind, 1, r, 0.8)
            assert isclose(u, 1 / hi) and isclose(v, 1 / lo)
            for t, within in (
                (lo, True),
                (hi, True),
                (lo * 0.99, False),
                (hi * 1.01, False),
            ):
                y = max(b * 0.8, a * 0.8 / t)
                assert (seam_line_residual(kind, y * t, y, r) <= 3 + 1e-8) == within


def test_distinct_declarations():
    equal = (100, 100, "seam_equal", 0, None)
    gather = (140, 100, "gather", 0, 1.4)
    assert not feasible([equal, gather], 0.8)
    assert feasible([equal, gather], 0.1)
    assert feasible([equal, (103, 100, "ease", 0, 0.06)], 1.0, 0.0)
    assert not feasible([gather, (100, 140, "gather", 1, 1.4)], 1.0)
    assert feasible([gather, gather], 1.0, 0.0)
