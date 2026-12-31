import math

from experiments.structure.grade_gather_stars import HI, LO, invert, pred, transfer


def test_inverse_clipping():
    for a in (-1.2, 1.5):
        for b in (-0.2, 1.2):
            for l, h in ((LO, HI), (LO, 0.6), (0.5, HI), (0.25, 0.71)):
                lower, upper = invert(a, b, l, h)
                for j in range(101):
                    x = LO + (HI - LO) * j / 100
                    value = min(HI, max(LO, a * x + b))
                    assert (l <= value <= h) == (lower <= x <= upper)


def test_star_selection_and_propagation():
    links = {1: {2: [2.0, 0.0, 13], 3: [1.0, 0.0, 19]}, 2: {4: [1.0, 0.0, 30]}}
    assert pred.stars([4, 3, 2, 1], links) == [
        (1, [(2, 2.0, 0.0), (3, 1.0, 0.0)]),
        (4, []),
    ]
    rows = {
        0: {"p": 1.5, "r": 1.2, "y": 300, "miss": 1},
        1: {"p": 1.4, "r": 1.44, "y": 300, "miss": 1},
    }
    groups = [
        {"ids": [0], "p": 1.5, "children": [{"ids": [1], "p": 1.4, "a": 2.0, "b": 0.0}]}
    ]
    assert transfer(rows, groups, "learned")["ok"] == 1
    assert transfer(rows, groups, "equal")["ok"] == 0
    assert math.isclose(
        pred.apply([["gather", 1, 1.5], ["gather", 0, 1.4]], groups, "learned")[1][2],
        2.25,
    )
