import numpy as np

from experiments.structure.robust_amount import bounds, select, votes


def test_closed_contact():
    grid = np.array([0.0, 1.0, 2.0])
    assert votes(grid, (grid[:2], grid[1:]), np.array([0.5, 1.0])).tolist() == [
        0.5,
        1.5,
        1.0,
    ]


def test_continuous_and_tie():
    rows = [(1.5, 150, 100), (1.57, 150, 100)]
    sem, safe = select(rows, "gather", 150, 100, 110, 1.5)
    assert 1.5 < sem < 1.57 and sem == safe
    sem, safe = select(
        [(1.5, 150, 100), (1.54, 150, 100)], "gather", 150, 100, 110, 1.5
    )
    assert sem == 1.5 and safe > sem


def test_conditional_transfer():
    for kind, t in (("ease", 0.2), ("gather", 1.5)):
        c = int(kind == "ease")
        for u in (0, 1, 3, 10, 100, 230):
            _, safe = bounds(np.array([t]), np.array([0.0]), kind, u)
            if c:
                assert safe[0][0] == 0.0
            for p in [x[0] + c for x in safe]:
                for b in np.linspace(0, u, 21):
                    assert p * (b + 0.99) / (t + c) - b <= 3 + 1e-10
                    if not c:
                        assert b - p * max(0, b - 0.99) / t <= 3 + 1e-10
