import numpy as np

from experiments.structure import nonlinear_motion as nl
from sewable.core.geometry import CubicBezier
from tests.test_free_boundary_lengths import sample


def test_exact_diagonal_budget():
    x = np.random.default_rng(7).uniform(-10, 10, (100, 2))
    np.testing.assert_allclose(abs(x @ nl.XY).sum(1), abs(x).max(1))


def test_nonlinear_jacobian_and_measurement():
    p, ops = sample()
    a = p.panels["a"]
    a.edges[0] = CubicBezier(a.vertices[0], [25.0, -19.0], [75.0, -11.0], a.vertices[1])
    for op in [
        ops,
        [["ease", ("b", 0), ("a", 0), 0.03], ["gather", ("a", 2), ("c", 0), 1.21]],
    ]:
        s = nl.System(p, op)
        x = np.random.default_rng(31).normal(size=s.size)
        v, j = s.measure(x)
        h = 1e-5
        f = np.array(
            [
                (s.measure(x + h * d)[0] - s.measure(x - h * d)[0]) / (2 * h)
                for d in np.eye(len(x))
            ]
        ).T
        np.testing.assert_allclose(f, j, atol=1e-7)
        q = nl.flex.apply(p, s.shifts(x)[s.keys])
        np.testing.assert_allclose(
            v.reshape(-1, 2).max(1),
            [max(0, nl.flex.residual(q, r) - nl.flex.turn.TOL) for r in op],
        )


def test_direct_solution_shared_vertices():
    p, ops = sample()
    ans = nl.solve(p, ops)
    q = nl.flex.apply(p, ans["motion"])
    assert ans["nfev"] <= 100
    assert all(nl.flex.residual(q, op) <= 3 for op in ops)
