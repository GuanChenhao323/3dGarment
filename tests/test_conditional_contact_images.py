from collections import Counter

import numpy as np
import pytest

from experiments.structure.conditional_contact_images import (
    decode,
    kernel,
    learn,
    pack,
    ridge,
    top,
    unpack,
)


def test_kernel_and_intercept():
    x = np.array([[1.0, 1.0], [1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
    a = kernel(x, 2)
    assert a[0, 1] == pytest.approx((1 + np.exp(-2)) / 2)
    assert kernel(x, 1)[0, 1] == pytest.approx(np.exp(-1))
    y = np.eye(3)
    w = ridge(a, 3, np.arange(3), y)
    assert np.allclose(w.sum(1), 1)
    assert np.allclose(w + 2, ridge(a, 3, np.arange(3), y + 2))


def test_missing_endpoint_is_not_a_negative_contact():
    p = np.array([[1, 0], [1, 0], [1, 0], [1, 1]], bool)
    c = np.array([[0], [0], [0], [2]])
    names = ["a", "b"]
    links = [("a", "b")]
    k = np.ones((5, 5))
    ctrl = learn(k, names, links, p, c, True)
    assert top(ctrl["unconditional", 0], 0) == 0
    assert top(ctrl["contact", 0], 0) == 2
    d = decode(0, names, links, ctrl, ctrl, (set(names), Counter({("a", "b"): 1})), 1)
    assert unpack(d["fixed"])[1][("a", "b")] == 2
    assert unpack(d["local"]) == ({"a"}, Counter())


def test_self_stitch_and_duplicate():
    g = pack({"a", "b"}, Counter({("b", "b"): 2}))
    assert unpack(g) == ({"a", "b"}, Counter({("b", "b"): 2}))
    g["links"] *= 2
    with pytest.raises(ValueError):
        unpack(g)
