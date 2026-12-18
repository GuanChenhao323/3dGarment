import numpy as np
import pytest
from paired_contour_prior import (
    bounded,
    changes,
    extract,
    filters,
    model,
    select,
    vector,
)


def design(a, b):
    return {
        "panels": [
            {"name": n, "verts": [[1, 0], [0, 1], [1, 1]], "edges": [None] * 3}
            for n in (a, b)
        ],
        "stitches": [[[a, 0], [b, 1], 1], [[b, 0], [a, 2], 0]],
    }


def test_no_names_and_order_preserved():
    rings, keys = extract(design("a", "b"))
    assert keys == extract(design("front", "side"))[1]
    assert keys[0, 1] == ((1, 0, 1), (1, 1, 0), ((0, 1, 1), (2, 0, 2)))
    assert vector(*rings) == pytest.approx(vector(rings[0] + 100, rings[1] - 25))
    d = design("a", "b")
    d["stitches"][1][0][1] = 1
    with pytest.raises(ValueError):
        extract(d)


def test_cross_block_preserves_shared_direction():
    xy = np.array([[1.0, 0], [0, 1], [0, 0]])
    m = model([vector(t * xy, t * xy) for t in range(-20, 21)], 6)
    a = filters(m)
    x = np.array([1, 0, 0, 0, -1, 0])
    u = np.r_[x, -x]
    assert u @ a["paired"][1] @ u > u @ a["separate"][1] @ u
    assert a["separate"][1][:6, 6:] == pytest.approx(np.zeros((6, 6)))
    v = np.r_[x, x]
    assert v @ a["paired"][1] @ v < v @ a["separate"][1] @ v


def test_center_and_disjoint_selection():
    rings, keys = extract(design("a", "b"))
    k = keys[0, 1]
    m = model([vector(*rings)] * 65, 6)
    bank = {k: (0, 65, filters(m))}
    pairs = select({(1, 2): k, (0, 1): k}, bank)
    assert pairs == [(0, 1, k)]
    rings[1] *= 4
    y = changes(rings, pairs, bank, "paired").reshape(2, 3, 2)
    assert y.mean(1) == pytest.approx(np.stack(rings).mean(1))


def test_common_scale_and_prior_cancellation():
    x = np.zeros((2, 2))

    def close(v):
        return v + 5

    assert bounded(x, x, close, close(x)) == pytest.approx(x)
    assert bounded(x, np.array([[20, 20], [8, 4]]), close, close(x)) == pytest.approx(
        np.array([[5, 5], [2, 1]])
    )
