import numpy as np
import pytest

from experiments.structure import detail_errors as d


def test_pool_and_training_scale():
    x = np.ones((3, 9, 32, 32))
    x[:, 3] = 2
    c, h = d.pool(x)
    assert c.shape == (3, 192)
    np.testing.assert_allclose(
        h.reshape(3, 8, 8, 6)[0, 0, 0],
        np.log(2.01 / 1.01) * np.array([1, 0, -1, 0, 0, 0]),
    )
    np.testing.assert_allclose(
        d.standard(np.array([[1], [2], [100]]), [0, 1]).ravel(), [-1, 1, 5]
    )


def test_deleted_error_correction():
    rng = np.random.default_rng(1212)
    data = tuple(rng.normal(size=(8, n)) for n in (12, 8, 4, 8))
    a = np.arange(6)
    b = np.arange(6, 8)
    t = np.linspace(1.2, 2.1, 6)
    result = d.predict(data, a, b, b[::-1], t)
    k = (d.kernel(data[0], np.arange(8), 6) + d.kernel(data[1], np.arange(8), 4)) / 2
    e = []
    for i in a:
        keep = a[a != i]
        z = d.Smooth(k[np.ix_(keep, keep)], t[keep])
        e.append(np.log(t[i] / z.predict(k[i, keep])[1]))
    q = d.kernel(data[-1], np.arange(8), 4)
    z = d.Smooth(q[:6, :6], np.exp(e))
    delta = np.array([z.predict(q[i, :6])[1] for i in b]) ** 0.5
    np.testing.assert_allclose(result[:, 4], result[:, 1] * delta)
    np.testing.assert_allclose(result[:, 5], result[:, 1] * delta[::-1])
    with pytest.raises(ValueError):
        d.predict(data, a, b, [1, 2], t)


def test_eligibility_and_denominators():
    x = tuple(np.ones((7, n)) for n in (6, 4, 4, 4))
    train = [(i, 1.5 + 0.1 * i, 100) for i in range(4)]
    obs = {
        (("a",), 3): train + [(4, 1.65, 100), (5, 1.65, 100)],
        (("b",), 4): train[:2] + [(4, 2.0, 100)],
    }
    rows, active = d.evaluate(list(range(7)), obs, x, np.arange(7) < 4, 4)
    a = d.tables(rows, active)["detail_coverage.csv"][0]
    assert (
        a["held"],
        a["gather_designs"],
        a["eligible_designs"],
        a["fully_covered"],
    ) == (3, 2, 2, 1)
    assert (a["requests"], a["eligible_requests"], active) == (3, 2, 1)
    assert not a["advance"]


def test_strict_decision():
    err = dict.fromkeys(d.ARMS, 1.0)
    n = dict.fromkeys(d.ARMS, 2)
    err["detail"] = 0.9
    assert not d.advance(err, n)
    n["detail"] = 3
    assert d.advance(err, n)
    err["repeat"] = 0.9
    assert not d.advance(err, n)
