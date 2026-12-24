import pytest

from experiments.structure import blind_radius as b


def test_radius_is_measured_from_shared_polygon():
    assert b.budget(None) == b.budget(9) == 10
    assert b.budget(48.25) == 48.25
    for x in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            b.budget(x)


def test_control_projection_preserves_solve_and_restores_scope(monkeypatch):
    monkeypatch.setattr(b.solver, "optimize", lambda *, budget=10: budget)
    monkeypatch.setattr(
        b, "solve", lambda d, rules: {k: b.solver.optimize() for k in rules}
    )
    assert b.project(None, {"a": 0, "b": 0}, 37) == {"a": 37, "b": 37}
    assert b.solver.optimize() == 10
    with pytest.raises(ValueError):
        b.project(None, {}, 2)


def test_solver_rejection_is_counted():
    r = b.positions(None, None, {"status": "solver_failed"}, 10)
    assert r["valid"] == 0 and b.budget(r["total"]) == 10
