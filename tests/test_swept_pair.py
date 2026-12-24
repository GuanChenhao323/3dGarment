import numpy as np
import pytest

from experiments.assembly import crossing_update as contact
from experiments.assembly import swept_pair as s


def transition(kind):
    a = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], float)
    if kind == "vf":
        b = np.array([[1, 1, 1], [1, 2, 2], [2, 1, 3]], float)
        c = b.copy()
        c[0, 2] = -1
    elif kind == "ee":
        b = np.array([[-1, 1, -1], [-1, 1, 1], [-3, 2, 0.5]], float)
        c = b + [2, 0, 0]
    else:
        raise ValueError
    return np.vstack([a, b]), np.vstack([a, c])


@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_crossing(kind):
    x, y = transition(kind)
    for ids in ([0, 1, 2, 3, 4, 5], [5, 3, 4, 1, 0, 2]):
        out = s.classify(x[ids], y[ids], contact.intersects)
        assert out["type"] == kind
        assert out["time"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        s.classify(y, x, contact.intersects)
    assert s.classify(x, y, lambda z: np.array_equal(z, y))["reason"] == "bracket"


def test_coplanar_and_boundary():
    x, y = transition("vf")
    x[3, 0] = y[3, 0] = 0
    assert s.classify(x, y, contact.intersects)["type"] == "uncertain"
    a, b = transition("ee")
    a[:, 2] = b[:, 2] = 0
    # Keep the coplanar triangles nondegenerate after dropping height.
    a[4, 1] = b[4, 1] = 2.5
    for z in (a, b):
        assert np.linalg.norm(np.cross(z[4] - z[3], z[5] - z[3])) > 0
    assert s.classify(a, b, contact.intersects)["type"] == "uncertain"


def test_finite_and_parallel():
    x, y = transition("vf")
    x[3, 0] = y[3, 0] = 5

    def paths(a, b):
        return [
            [s.path(u, v) for u, v in zip(p, q, strict=True)]
            for p, q in zip(a, b, strict=True)
        ]

    assert not list(s.candidates(paths(x, y), (3,), (0, 1, 2), "vf"))
    x, y = transition("ee")
    x[4] = x[3] + [0, 1, 0]
    y[4] = y[3] + [0, 1, 0]
    assert next(s.candidates(paths(x, y), (0, 2), (3, 4), "ee"))[2] == "coplanar"
    assert len(list(s.queries())) == 15


def test_votes():
    def pair(k, t=1, u="integrate"):
        return {"type": k, "terminal": t, "onset": u}

    assert contact.vote([pair("ee"), pair("vf", 0), pair("vf", 1, "vt")]) == "ee"
    assert contact.vote([pair("ee"), pair("vf")]) == "mixed"
    assert contact.vote([pair("uncertain"), pair("vf")]) == "uncertain"
    assert contact.vote([pair("vf", 0)]) == "other"
