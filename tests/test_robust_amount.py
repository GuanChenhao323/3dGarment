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


def test_interval_search_against_direct_residuals():
    rng = np.random.default_rng(32)
    for kind in ("gather", "ease"):
        c = int(kind == "ease")
        for _ in range(40):
            amounts = rng.uniform(0.02, 0.4, 12) if c else rng.uniform(1.1, 2.4, 12)
            uses = rng.uniform(10, 220, 12)
            obs = list(zip(amounts, uses * (amounts + c), uses, strict=True))
            x, y = select(obs, kind, 120.0, 100.0, 120.0, amounts[0])
            grid = np.r_[x, y, np.linspace(0 if c else 1.1, 0.5 if c else 3.0, 1001)]
            ratio = (grid[:, None] + c) / (amounts + c)
            sem = np.abs(ratio - 1) * uses <= 3 + 1e-10
            safe = sem & (120.99 * ratio - 120 <= 3 + 1e-10)
            if not c:
                safe &= 120 - 119.01 * ratio <= 3 + 1e-10
            log = -0.5 * (
                ((uses * (amounts + c) - 120) / 13.6) ** 2 + ((uses - 100) / 13) ** 2
            )
            w = np.exp(log - log.max())
            a = (sem * w).sum(axis=1)
            b = (safe * w).sum(axis=1)
            assert a[0] >= a.max() - 1e-10 and a[1] >= a.max() - 1e-10
            assert b[1] >= b[a >= a.max() - 1e-13].max() - 1e-10
