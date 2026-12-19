import itertools

import numpy as np
import pytest
from decode_boundary_bundles import Decoder
from plan_stitch_risk import Estimate, canonical


def test_marginals():
    # Two serializations of the first seam, one shared gather after reversal.
    keys = [("x",), ("x", "x")]
    vocab = [
        [(), (1, 1, 1, 1), (1, 1, 0, 0)],
        [(), ((0, 1, 0),), ((0, 1, 2), (2, 3, 0))],
    ]
    m = {
        "parent": [0, 1, 2, 3, 4, 4, 5],
        "bank": [
            [],
            [],
            [],
            [],
            [([3], [0.1], 4), ([1], [0.1], 6)],
            [([4, 0], [0.1, 0], 7)],
        ],
    }
    model = Estimate(Decoder(keys, vocab), m)
    # The smaller vector has support from the second bundle.
    p = np.array([0.25, 0.4, 0.35, 0.1, 0.15, 0.25, 0.5])
    a, t, chosen = model.scores(np.log(p))
    assert chosen[4] == 0
    assert np.allclose(a[:3], [0.5, 1.15, 1.10])
    assert np.allclose(t[:3], a[:3])
    unsigned = [set(), {0}, {0}, {0, 1}]
    typed = [set(), {(0, 3)}, {(0, 1)}, {(0, 3), (1, 0)}]

    def decrease(events, i):
        return sum(
            q * (len(truth) - len(truth ^ events[i]))
            for q, truth in zip(p[3:], events, strict=True)
        )

    for h, ix in ((3, 0), (4, 1), (5, 3)):
        assert a[h] == pytest.approx(decrease(unsigned, ix))
        assert t[h] == pytest.approx((decrease(unsigned, ix) + decrease(typed, ix)) / 2)
    alt = model.scores(np.log(p) + np.array([3] * 3 + [-7] * 4))
    assert np.allclose(a, alt[0]) and np.allclose(t, alt[1])
    with pytest.raises(ValueError):
        model.scores(p[:-1])


def test_serialization():
    for c, f in itertools.product(range(7), range(4)):
        assert canonical(canonical(c, f), f) == c
        assert canonical(c, f) == canonical(c, f ^ 1)
    assert [canonical(i, 2) for i in range(7)] == [0, 2, 1, 4, 3, 6, 5]


def test_identical_drawing_control():
    from grade_stitch_risk import validate

    z = {"actions": [1], "operations": [0]}
    q = {"actions": [1], "operations": [["gather", 0, 1.1]]}
    plans = {"base_typed": z, "read": q, "joint": q, "address": z}
    assert validate(plans) == {"changed_read": 1, "changed_draw": 0, "changed_base": 0}
    plans["read"] = {"actions": [2]}
    with pytest.raises(ValueError):
        validate(plans)
