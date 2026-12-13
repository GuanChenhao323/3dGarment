import numpy as np
from draw_feed_interval import cover


def test_intervals_against_all_breakpoints():
    rng = np.random.default_rng(1212)
    for n in range(1, 6):
        for _ in range(15):
            p = rng.integers(0, 6, size=(n, 7))
            p[:, 2] += 1
            cdf = p.cumsum(1) / p.sum(1, keepdims=True)
            d = rng.uniform(15, 450, size=n)
            step = 0.025
            x, (a, b) = cover(cdf, d, step)
            t = np.unique(np.r_[0, cdf.flatten()])
            best = max(
                r - l
                for l in t
                for r in t
                if r > l
                and (((cdf < r).sum(1) - (cdf <= l).sum(1)) * d * step <= 6).all()
            )
            assert abs(b - a - best) < 1e-10
            for z in [(cdf < b).sum(1), (cdf <= a).sum(1)]:
                assert (abs(z - x) * step * d <= 3 + 1e-8).all()


def test_coupled_modes_and_one_bin():
    c = np.array([[0.6, 1], [0.4, 1]])
    x, interval = cover(c, np.array([200, 200]), 0.1)
    assert np.all(x == 0) or np.all(x == 1)
    assert abs(interval[1] - interval[0] - 0.4) < 1e-12
    x, interval = cover(c, np.array([60, 60]), 0.1)
    assert interval == [0, 1] and np.all(x == 0.5)
