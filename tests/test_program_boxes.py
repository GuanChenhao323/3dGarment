import math
from itertools import combinations

import numpy as np
from predict_program_boxes import intersecting, select


def test_exact_search():
    rng = np.random.default_rng(1212)
    for n in range(1, 10):
        for _ in range(12):
            a = rng.random((n, n)) < 0.65
            a = np.triu(a, k=1)
            a = a | a.T
            w = rng.integers(1, 8, n).tolist()
            adj = [sum(1 << j for j in range(n) if a[i, j]) for i in range(n)]

            def score(ix, w=w, n=n):
                return sum(w[j] for j in ix), sum(1 << (n - 1 - j) for j in ix)

            best = max(
                score(ix)
                for k in range(n + 1)
                for ix in combinations(range(n), k)
                if all(a[i, j] for i, j in combinations(ix, 2))
            )
            assert score(intersecting(adj, w)) == best


def test_discrete_decision_and_overlapping_ranges():
    equal = (0, 0, 0)
    ease = (1, math.log(1.04), 100)
    rows = [
        [equal, ease],
        [equal, (1, math.log(1.08), 100)],
        [(6, math.log(1.2), 100), equal],
    ]
    joint, sep, idx = select(rows, [0, 0], [0.35, 0.3, 0.35], separate=True)
    assert idx == [0, 1] and joint == sep and joint[0] == 0
    assert joint[1][:2] == ["ease", 0] and 0.05 < joint[1][2] < 0.07
    win, _, idx = select(rows, [0, 0], [0.15, 0.2, 0.65])
    assert idx == [2] and win == [["gather", 1, 1.2], 0]


def test_incoherent_modes():
    a = (0, 0, 0)
    b = (3, math.log(1.1), 100)
    rows = [[a, b, b], [b, a, b], [b, b, a]]
    joint, sep, idx = select(rows, [0] * 3, [1.0, 1.0, 1.0], separate=True)
    assert idx == [0] and joint[0] == 0 and all(sep)


def test_pairwise_cosines():
    from exchange_program_boxes import area

    sim = np.array([0.1, 0.1, 0.2, 0.3])
    pos = np.array([True, False, False, True])
    assert area(sim, pos) == 0.625
    assert area(-sim, pos) == 0.375


def test_conditioning():
    from conditional_box_ranking import contrast

    v = np.array([0.5, 0.6, 0.7, 0.2])
    a, b, c = np.eye(3, dtype=bool)[:, [0, 1, 1, 2]]
    r = contrast(v, a, b, c)
    assert r["amount"] == 0 and r["other"] == 1 and r["full"] == 1 / 3
    assert contrast(v[:3], a[:3], b[:3], c[:3]) == {"amount": 0}
