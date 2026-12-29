import math
from fractions import Fraction

from experiments.structure import shared_gather_intervals as calc


def test_exact_boundary_and_unreachable():
    a = calc.interval(1.5, 30)
    b = calc.interval(1.8, 36)
    assert a[1] == b[0] == Fraction(33, 20)
    assert calc.minimum([a, b]) == [a[1]]
    assert calc.minimum([calc.interval(4, 100)]) is None
    assert len(calc.minimum([a, calc.interval(1.8, 37)])) == 2


def run(r=(1.5, 1.5), x=(1.01, 1.01), step=0.005):
    seams = [
        {"length": 100, "ratio": q, "bundle": j, "call": 0} for j, q in enumerate(r)
    ]
    rows = [[math.log(f) * 100 / step for f in x]] * 2
    return calc.score(1, seams, r, {"a": ([step, step / 2], rows)})


def test_group_and_offset():
    a = run()
    assert a == run()
    assert a["stats"]["advance"] == 1 and a["stats"]["cross_bundle"] == 1
    assert a["stats"]["random_hits"] == calc.PERM
    b = run((1.5, 2))
    assert b["stats"]["shared"] == 0 and b["metrics"]["response"]["pass"] == 0
    assert b["stats"]["random_hits"] == 0


def test_direction_and_unresponsive():
    assert run(x=(1.01, 0.99))["stats"]["fewer"] == 0
    assert run(x=(1, 1))["stats"]["complete"] == 0
    assert run(x=(1, 1))["metrics"]["response"]["groups"] == 2
    assert calc.signs(4, -4) == calc.signs(-4, 4) == calc.signs(3, 5) == 0
    assert calc.signs(-4, -4) == -1
    assert run(x=(1.01, 1.01), step=-0.005)["stats"]["advance"] == 1


def test_edit_breaks_tie_and_scale_limit():
    a = run(x=(1.01, 1.15))
    assert a["metrics"]["response"]["pass"] == 1 and a["stats"]["fresh"] == 0
    b = run(r=(2.95, 2.95), x=(1.045, 1.01))
    assert b["stats"]["joint"] == 1
    assert b["stats"]["shared"] == 1
    # Both members can be assigned one number after editing. The first
    # member scales up too quickly to retain a feasible common baseline.
    c = run(r=(2.85, 2.99), x=(1.08, 1.01))
    assert c["stats"]["joint"] == 1 and c["stats"]["shared"] == 0
