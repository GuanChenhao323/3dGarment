from collections import defaultdict
from itertools import product

import numpy as np
from predict_gather_vectors import boxes, decide, normalize, optimize


def test_exhaustive():
    rng = np.random.default_rng(18)
    for d in (1, 2, 3, 4):
        for _ in range(12):
            w = normalize(rng.normal(size=(6, 3)))
            t = rng.integers(11, 22, (6, d)) / 10
            a, b = boxes(t, rng.choice([0, 60, 180], size=d))
            m, v, base, score = optimize(a, b, w)

            def mass(point, a=a, b=b, w=w):
                return w[((a <= point) & (b >= point)).all(1)].sum(0)

            grid = list(product(*(np.unique(x) for x in a.T)))
            vals = np.array([mass(point) for point in grid])
            np.testing.assert_allclose(score, vals.max(0), atol=1e-12)
            for j in range(3):
                expect = (
                    m[j]
                    if score[j] <= base[j] + 1e-12
                    else grid[int(np.argmax(vals[:, j] >= score[j] - 1e-12))]
                )
                np.testing.assert_array_equal(v[j], expect)
                np.testing.assert_allclose(mass(v[j])[j], score[j], atol=1e-12)
            if d == 1:
                np.testing.assert_array_equal(m, v)


def test_disjoint_marginals_and_tie():
    a = np.array([[1.2, 2], [2, 1.2]])
    m, v, s, t = optimize(a, a, np.full((2, 1), 0.5))
    assert m.tolist() == [[1.2, 1.2]] and v.tolist() == [[1.2, 2]]
    assert s[0] == 0 and t[0] == 0.5


def test_closed_intervals():
    a = np.array([[1.1], [1.2]])
    b = np.array([[1.2], [2.0]])
    m, v, s, t = optimize(a, b, np.full((2, 1), 0.5))
    assert s[0] == t[0] == 1 and m[0, 0] == v[0, 0] == 1.2


def test_unsupported():
    groups = [{"key": ["x", "y"], "slots": [1, 2], "raw": [1.2, 1.6]}]
    p = decide(
        groups, {1: {"values": {"shared": 1.4}}}, defaultdict(dict), None, None, 1
    )
    assert p["common"] == 0 and set(groups[0]["values"].values()) == {1.4}
