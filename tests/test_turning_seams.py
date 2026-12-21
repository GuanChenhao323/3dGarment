import numpy as np
import pytest

from experiments.structure import contact_obstructions as audit
from experiments.structure import turning_seams as solver
from sewable.core.geometry import QuadBezier
from tests.test_free_boundary_lengths import sample


def test_similarity_and_continuous_bound():
    p, _ = sample()
    a = p.panels["a"]
    e = QuadBezier(a.vertices[0], [50.0, 20.0], a.vertices[1])
    a.edges[0] = e
    motion = {k: np.zeros_like(v.vertices) for k, v in p.panels.items()}
    motion["a"][1, 1] = 8.0
    f = solver.transform(p, motion).edge(("a", 0))
    assert f.length() / e.length() == pytest.approx(np.hypot(100, 8) / 100)
    assert np.allclose(f.pts[1], [48.4, 24.0])
    for t in np.linspace(0.0, 1.0, 100):
        assert abs(e.point(t) - f.point(t)).sum() <= 10.0
    motion["a"][1, 1] = 10.1
    with pytest.raises(ValueError):
        solver.transform(p, motion)


@pytest.mark.parametrize("turn", [True, False])
def test_shared_vertices(turn):
    p, ops = sample()
    trial = solver.candidate(p, ops, turn)
    assert trial["status"] == "accepted"
    q = solver.transform(p, trial["steps"][-1]["motion"])
    assert all(solver.residual(q, o) <= 3 for o in ops)
    assert all(solver.residual(p, o) == 30 for o in ops)


def test_interval_and_gather():
    p, _ = sample()
    ops = [["ease", ("b", 0), ("a", 0), 0.35], ["gather", ("a", 2), ("c", 0), 1.5]]
    trial = solver.candidate(p, ops, True)
    assert trial["status"] == "accepted"
    q = solver.transform(p, trial["steps"][-1]["motion"])
    assert all(solver.residual(q, o) <= 3 for o in ops)
    assert (
        solver.candidate(p, [["gather", ("b", 0), ("a", 0), 4]], True)["status"]
        == "linear"
    )


def test_fixed_panels():
    assert audit.rotation({0: 2, 1: 0, 2: 1}, 3)
    assert not audit.rotation({0: 2, 1: 1, 2: 0}, 3)
    g = ({"a": 3, "b": 4}, [(("a", 1), ("b", 2), 1)])
    assert audit.mapped(g, {"a": "x", "b": "y"}) == (
        {"x": 3, "y": 4},
        [(("x", 1), ("y", 2), 1)],
    )
    with pytest.raises(ValueError):
        audit.mapped(g, {"a": "x", "b": "x"})


def test_unknown_is_not_an_infeasibility_certificate(monkeypatch):
    from types import SimpleNamespace

    methods = []

    def mock(**kwargs):
        methods.append(kwargs["method"])
        return SimpleNamespace(status=4, success=False, message="unknown")

    monkeypatch.setattr(solver, "linprog", mock)
    p, ops = sample()
    assert solver.candidate(p, ops, True)["status"] == "unknown"
    assert methods == ["highs-ds", "highs-ipm"]
