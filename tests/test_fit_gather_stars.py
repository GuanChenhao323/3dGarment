import numpy as np

from experiments.structure.fit_gather_stars import fit


def test_actual_leave_one_out():
    x = np.linspace(0.2, 0.8, 29)
    y = 0.7 * x + 0.1 + 0.001 * np.sin(17 * x)
    y[8] += 0.05
    w = np.linspace(90, 150, len(x))
    a, b, n, hits = fit(x, y, w)
    actual = []
    for j, t in enumerate(x):
        u, v = np.polyfit(np.delete(x, j), np.delete(y, j), 1)
        actual.append(abs(np.expm1(u * t + v - y[j])) * w[j] <= 3)
    assert abs(a - 0.7) < 0.02 and abs(b - 0.1) < 0.02
    assert hits == sum(actual) == n - 1
    assert fit(x[:10], y[:10], w[:10]) is None
    assert fit(x, np.ones_like(y), w) is None
    singular = np.ones_like(x) * 0.5
    singular[-1] = 0.8
    assert fit(singular, singular, w) is None
