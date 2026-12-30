from itertools import product

import numpy as np
import pytest

from experiments.structure.predict_edit_margin import dec, enumerate_changes


def tiny():
    # Panel a is sewn to itself or to b, c is independently optional.
    keys = [("a",), ("b",), ("c",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 1, 0), (1, 0, 0), (0, 1, 1)],
        [(), (1, 0, 0)],
        [(), (0, 0, 0)],
        [(), ((0, 1, 0),), ((1, 2, 0),)],
        [(), ((0, 0, 0),)],
    ]
    s = dec.Search(keys, vocab)
    fine = np.array([10.0, 0.0, 2.0, 0.1, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.2, 0.0, 1.0])
    return s, fine


@pytest.mark.parametrize("mode", ["sum", "margin"])
def test_matches_enumerated_optima_and_excludes_graph_aliases(mode):
    s, f = tiny()
    options = [range(a, b) for a, b in zip(s.offsets[:-1], s.offsets[1:], strict=True)]
    feasible = {}
    for ids in product(*options):
        v = np.array(ids)
        t = s.A[:, v].sum(axis=1).A1
        if np.all(t >= s.lo) and np.all(t <= s.hi):
            graph = tuple(s.codes[v])
            if graph not in feasible or f[v].sum() < f[feasible[graph]].sum():
                feasible[graph] = v
    base = min(feasible.values(), key=lambda v: f[v].sum())
    plans, stop, calls = enumerate_changes(s, base, f, mode, width=5)
    assert stop == "exhausted" and len(plans) == len(feasible) == 4 and calls >= 4

    def objective(v):
        d = int((s.codes[v] != s.codes[base]).sum())
        return (f[v].sum() - f[base].sum()) / (max(d, 1) if mode == "margin" else 1)

    assert {tuple(s.codes[v]) for v in plans} == set(feasible)
    assert [objective(v) for v in plans] == pytest.approx(
        sorted(map(objective, feasible.values()))
    )
    assert (s.codes[plans[1]] != s.codes[base]).sum() == (1 if mode == "sum" else 3)


def test_abort_preserves_first_feasible_plan(monkeypatch):
    s, f = tiny()
    monkeypatch.setattr(s, "next_plan", lambda *args: (None, "node_limit"))
    base = s.offsets[:-1] + [1, 0, 0, 1, 0]
    plans, stop, calls = enumerate_changes(s, base, f, "margin")
    assert len(plans) == 1 and stop == "node_limit" and calls == 1
