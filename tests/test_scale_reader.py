import math

import numpy as np
import pytest
from predict_scale_reader import assemble, grid_choice, menu


def test_touching_intervals_and_ties():
    lo = np.array([1.0, 2.0, 4.0])
    hi = np.array([2.0, 3.0, 4.0])
    v = np.array([4.0, 2.0, 1.5, 3.0])
    w = np.array([[1.0, 1.0, 2.0], [2.0, 1.0, 1.0]])
    assert grid_choice(lo, hi, w, v).tolist() == [0, 1]
    with pytest.raises(ValueError):
        grid_choice(hi, lo, w, v)


def test_menu_and_mass():
    a, m, b = map(math.log, (1.1, 1.6, 2.9))
    v = menu((a, m, b))
    assert len(v) == 32 and v[0] == m and (v > a).all() and (v < b).all()
    rng = np.random.default_rng(12)
    lo, hi = np.sort(rng.uniform(a, b, (2, 91)), axis=0)
    w = rng.uniform(0.01, 1, (5, len(lo)))
    for n in (8, 32):
        got = grid_choice(lo, hi, w, v[:n])
        assert got.tolist() == [
            int(
                np.argmax(
                    [
                        sum(t for l, r, t in zip(lo, hi, row) if l <= x <= r)
                        for x in v[:n]
                    ]
                )
            )
            for row in w
        ]


def test_same_scale_for_parallel_stitches():
    opts = {
        (0, 0): [
            (1, ["ease", 0, 0.2], 1.1, 1.4),
            (2, ["ease", 1, 0.2], 1.1, 1.4),
            (0, 0, 1.0, 1.0),
        ]
    }
    out = assemble(
        [(0, 0, t) for t in (2, 0, 1)], {(0, 0): ([], [math.log(1.3)] * 6)}, opts
    )
    for k, (equal, left, right) in out.items():
        assert equal == 0 and left[:2] == ["ease", 0] and right[:2] == ["ease", 1]
        assert left[2] == right[2] == pytest.approx(0.2 if k == "original" else 0.3)
