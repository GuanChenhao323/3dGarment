import numpy as np
import pytest
from audit_panel_sources import match, propagation
from panel_chord_transfer import METHODS, combine
from project_panel_chords import make
from projected_chord_tables import STATUS, gate, movement


def test_gate():
    b = dict.fromkeys(STATUS, 0) | {
        "verified": 114,
        "joint": 58,
        "t1_fail": 80,
        "iou_ppm": 370000000,
        "f1_ppm": 385000000,
    }
    a = {**b, "verified": 115, "iou_ppm": 369000000}
    z = {m: b for m in METHODS} | {"aligned": a}
    assert gate(z, 500)["advance"] == gate(z, 500)["beats_scale"] == 1
    assert gate({**z, "scale": a}, 500)["beats_scale"] == 0
    assert not gate({**z, "shift": a}, 500)["advance"]
    for k, v in (
        ("joint", 57),
        ("solver_failed", 1),
        ("t1_fail", 81),
        ("iou_ppm", 368999999),
        ("verified", 114),
    ):
        assert not gate({**z, "aligned": {**a, k: v}}, 500)["advance"]


def test_source_equality():
    a = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    b = a + 5
    key = {"p": [None] * 3}
    raw = {1: (key, {"p": a}), 2: (key, {"p": b})}
    p = {
        "candidates": {"p": {"source": 2, "vertices": combine(a, a, b)}},
        "rank": 1,
        "rings": key,
    }
    q = {"owners": {"aligned": "aligned", "shift": "aligned"}}
    stats = match(p, q, raw)
    assert (
        stats["equal_raw"] == 0
        and stats["equal_centered"] == stats["shared_solve"] == 1
    )
    p["candidates"]["p"]["source"] = 1
    with pytest.raises(ValueError):
        match(p, q, raw)


def test_propagation():
    x = np.zeros((3, 2))
    base = {"a": x, "b": x, "c": x}
    after = {"a": x + 1, "b": x + 6, "c": x + 1.0e-9}
    result = propagation(base, after, {"a"})
    assert result["direct"] == result["indirect"] == result["indirect_over"] == 1
    assert result["direct_over"] == 0


def test_budget_and_invalid_solutions():
    def row(step, valid):
        return {
            "scores": {"a": {"valid": valid}},
            "motion": {"a": {"start_um": 12000, "end_um": 12500, "solve_um": step}},
        }

    assert movement([row(10000, 1), row(0, 0)], "a")["solve_um"] == 10000
    with pytest.raises(ValueError):
        movement([row(10001, 1)], "a")


def test_differential_closure(monkeypatch):
    import project_panel_chords as impl

    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    monkeypatch.setattr(impl, "named", lambda *args: (None, {"p": x}))
    monkeypatch.setattr(impl, "parse_output", lambda *args: (None,))
    monkeypatch.setattr(impl, "motion", lambda *args: None)
    monkeypatch.setattr(impl, "operator", lambda *args: lambda x: 2 * x + 7)
    monkeypatch.setattr(impl, "revise", lambda obj, v, rules: v)
    item = {"drawing": {"geometry": {}}, "rules": []}
    r = make({"candidates": {}}, item, ["p"])
    assert not r["entries"] and set(r["owners"].values()) == {"original"}
    v = {"original": x, "aligned": x + 3, "shift": x + 3, "scale": x}
    r = make({"candidates": {"p": {"vertices": v}}}, item, ["p"])
    assert r["owners"]["shift"] == "aligned" and r["owners"]["scale"] == "original"
    np.testing.assert_array_equal(r["entries"]["aligned"], x + 6)
