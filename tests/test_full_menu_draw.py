import numpy as np
import pytest

from experiments.structure import full_menu_draw as mod


def test_mass_and_zero_degree():
    cat = mod.categories(
        [("a",), ("a", "b")],
        [[[], [0, 0, 0], [1, 1, 0], [1, 0, 1]], [[], [(0, 0, 0)], [(1, 1, 1)]]],
    )
    assert cat.tolist() == [0, 1, 2, 2, 3, 4, 4]
    x = np.array([[1.0, 2, 3, 4, 5, 6, 7, 8], [3.0, 2, 1, 5, 2, 3, 4, 5]])
    parent = np.array([0, 1, 2, 3, 4, 5, 5, 6])
    starts = np.array([0, 1, 2, 3, 4, 5, 7])
    slots = np.array([0] * 4 + [1] * 3)
    y, p, r, d = mod.masses(
        np.log(x) + np.array([1000, -1000])[:, None], starts, parent, slots, cat
    )
    direct = np.hstack(
        [z / z.sum(1, keepdims=True) for z in np.split(x, 2, axis=1)]
    ).mean(0)
    np.testing.assert_allclose(y, direct)
    assert p[5] == pytest.approx(y[5] + y[6])
    assert r[5] == pytest.approx(max(y[5], y[6]))
    assert d[5] == pytest.approx(p[5] + p[6])
    assert d[1] == pytest.approx(p[1])
    assert p[2] < p[1] + p[3] and d[2] == pytest.approx(p[2] + p[3])


def test_reward_credit_and_mask():
    p = np.array([0.4, 0.35, 0.25])
    z = mod.rewards(
        p,
        np.array([0.4, 0.18, 0.25]),
        np.array([0.4, 0.6, 0.6]),
        np.array([True, False, False]),
        np.log(p),
    )
    assert [np.argmax(z[k]) for k in mod.ARMS] == [0, 0, 0, 1, 0, 2]
