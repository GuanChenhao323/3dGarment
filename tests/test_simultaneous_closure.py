import numpy as np
import pytest
from simultaneous_closure import close, curves, equations, incidence, measure

from sewable.gen.schema import _decode_edge


def test_generated_curve_jacobians():
    edges = [
        ["line"],
        ["quad", [2, -3]],
        ["cubic", [2, 8], [-4, 5]],
        ["arc", 1.0],
        ["arc", -38.0],
    ]
    d = np.array([[15.0, 2.0]] * len(edges))
    model = curves(edges)
    length, deriv = measure(d, model)
    np.testing.assert_allclose(
        length,
        [
            _decode_edge(e, np.zeros(2), v).length()
            for e, v in zip(edges, d, strict=True)
        ],
        atol=1e-8,
    )
    for j in range(2):
        change = np.eye(2)[j] * 1e-5
        observed = (
            measure(d + change, model)[0] - measure(d - change, model)[0]
        ) / 2e-5
        np.testing.assert_allclose(deriv[:, j], observed, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("r", [1.0, 1.4])
def test_size_free_to_change_with_loop_closure(r):
    d = np.array(
        [
            [24.0, 3.0],
            [0.0, 12.0],
            [-19.0, 0.0],
            [0.0, -8.0],
            [13.0, 0.0],
            [0.0, 21.0],
            [-16.0, 0.0],
            [1.0, -23.0],
        ]
    )
    edges = np.array([[0, 4], [2, 6]])
    factors = np.array([[1 / r, -1.0], [1.0, -1.0]])
    spec = curves([["line"]] * 8)
    x, s = close(d, [4, 4], edges, factors, spec)
    assert s["updates"] > 0 and not s["stalled"]
    np.testing.assert_allclose(incidence([4, 4]) @ x.flatten(), 0, atol=1e-7)
    np.testing.assert_allclose(equations(x, edges, factors, spec)[0], 0, atol=1e-4)


def test_no_change_if_feasible():
    d = np.array([[20.0, 0.0], [0.0, 10.0], [-20.0, 0.0], [0.0, -10.0]])
    x, _ = close(
        d, [4], np.array([[0, 2]]), np.array([[1.0, -1.0]]), curves([["line"]] * 4)
    )
    np.testing.assert_allclose(x, d)
