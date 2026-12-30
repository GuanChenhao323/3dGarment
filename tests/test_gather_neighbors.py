from pathlib import Path

import numpy as np
import pytest

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


@pytest.fixture
def solver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure import gather_neighbors

    return gather_neighbors


def piece(name, w, d=0):
    v = np.array([[0, 0], [w, 0], [w + d, 80], [-d, 80]], float)
    endpoints = [(i, (i + 1) % 4) for i in range(4)]
    return Panel(name, v, endpoints, [Line(v[i], v[j]) for i, j in endpoints])


def test_protect_neighbor(solver):
    p = Pattern(
        "demo",
        {k.name: k for k in [piece("a", 132), piece("b", 100, 60), piece("c", 110)]},
        [],
    )
    ops = [
        ["gather", ["a", 0], ["b", 0], 1.5],
        ["ease", ["c", 0], ["b", 1], 0.3],
        ["ease", ["c", 2], ["b", 3], 0.3],
    ]
    assert solver.targets(p, ops) == [0]
    assert solver.residual(p, ops[0]) == 12
    refs = solver.outside(ops, [0])
    for flag in (False, True):
        q, code = solver.refine(p, p, ops, flag)
        assert code.startswith("step")
        assert solver.residual(q, ops[0]) < 12
        assert not any(solver.residual(q, op) > 3 for op in ops[1:])
        assert (max(solver.changes(p, q, refs)) <= 0.5) == flag
    assert solver.residual(p, ops[0]) == 12
    ops[0][-1] = 1.32
    assert solver.refine(p, p, ops, True) == (p, "idle")


def test_no_second_budget(solver):
    raw = Pattern("demo", {"a": piece("a", 100), "b": piece("b", 140)}, [])
    p = raw.copy()
    for k, delta in (("a", 10), ("b", -10)):
        panel = p.panels[k]
        panel.vertices[:, 0] += np.array([-delta, delta, delta, -delta])
        panel.sync_edges()
    for flag in (False, True):
        assert solver.refine(raw, p, [["gather", ["a", 0], ["b", 0], 2.0]], flag) == (
            p,
            "stationary",
        )
