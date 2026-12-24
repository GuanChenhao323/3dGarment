import pytest

from experiments.structure import timing_radius as t


def test_radius_scoped_and_exception_safe(monkeypatch):
    monkeypatch.setattr(t.solver, "optimize", lambda *, budget=10: budget)
    monkeypatch.setattr(
        t.src, "project", lambda _, p: {"declared": t.solver.optimize()}
    )
    assert t.project(None, [], 45) == 45
    assert t.solver.optimize() == 10
    with pytest.raises(ValueError):
        t.project(None, [], 7)
    monkeypatch.setattr(t.src, "project", lambda _, p: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        t.project(None, [], 25)
    assert t.solver.optimize() == 10


def test_replay_tolerance_and_numerical_failure(monkeypatch):
    monkeypatch.setattr(t.solver, "optimize", lambda *a, **k: {"radius": 20.0})
    monkeypatch.setattr(t.solver, "restore", lambda *a: None)
    monkeypatch.setattr(t.motion, "peak", lambda *a: 20.0)
    monkeypatch.setattr(t, "residual", lambda *a: 3.000001)
    monkeypatch.setattr(t, "failures", lambda _: [])
    assert t.diagnose(None, [1], 19)["cause"] == "over_radius"
    assert t.diagnose(None, [1], 20)["cause"] == "clean"
    monkeypatch.setattr(t, "failures", lambda _: ["spike"])
    assert t.diagnose(None, [1], 20)["cause"] == "cut"
    monkeypatch.setattr(t, "residual", lambda *a: 3.1)
    assert t.diagnose(None, [1], 20)["cause"] == "unresolved"
    monkeypatch.setattr(t.solver, "optimize", lambda *a, **k: None)
    assert t.diagnose(None, [1], 20)["cause"] == "infeasible"
