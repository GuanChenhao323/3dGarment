from fractions import Fraction as F

import numpy as np
import pytest

from experiments.structure import seam_envelope as m


def test_continuum():
    rng = np.random.default_rng(512)
    for a, b in rng.integers(1, 150, size=(100, 2)):
        a, b = int(a), int(b)
        band = m.envelope(a, b)
        assert m.excess(band, a, b) == 0
        assert sorted((d, c) for c, d in band) == m.envelope(b, a)
        x, y = map(int, rng.integers(1, 150, size=2))
        bound = m.excess(band, x, y)
        for s, t, u, v in ((a, b, x, y), (b, a, y, x)):
            for q in (F(i, 33) for i in range(1, 34)):
                if q <= F(10, 11) and abs(q * s - t) <= 3:
                    assert abs(q * u - v) - 3 <= bound
                if q >= F(2, 3) and max(q * s - t, t - s) <= 3:
                    assert max(q * u - v, v - u) - 3 <= bound


def test_short_edges_and_boundaries():
    assert m.excess(m.envelope(100, 100), 130, 130) == 0
    assert m.excess(m.envelope(100, 100), 103, 100) == 0
    assert m.excess(m.envelope(100, 100), np.nextafter(103.0, 104.0), 100) > 0
    assert m.excess(m.envelope(2, 2), 4, 4) == 1
    assert m.excess(m.envelope(200, 100), 220, 110) == F(3, 10)
    assert m.excess(m.envelope(200, 100), 180, 90) == 0
    with pytest.raises(ValueError):
        m.envelope(0, 1)


def test_rank_without_truth():
    g = {"cert": 1, "cut": 0, "risk": 0, "motion": 20, "emitted": 1, "bad": 1}
    r = {"cert": 0, "cut": 0, "risk": 2, "motion": 10, "emitted": 0, "bad": 0}
    c = m.choose(g, r, "emitted")
    assert c["protected"] == c["robust"] == 0
    assert c["reader_first"] == c["motion"] == c["fallback"] == 1
    assert m.choose(g, g, "emitted")["protected"] == 0
