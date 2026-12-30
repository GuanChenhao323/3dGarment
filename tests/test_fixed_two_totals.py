from pathlib import Path

import numpy as np
import pytest


def test_totals(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.fixed_two_totals import constraints, pred, solve

    decoder = pred.dec.Search(
        [("a",), ("b",), ("a", "a"), ("a", "b")],
        [
            [(), (1, 1, 0, 0), (1, 0, 0, 0)],
            [(), (1, 0, 0, 0)],
            [(), ((0, 1, 0),)],
            [(), ((0, 0, 0),)],
        ],
    )
    rows = constraints(decoder)
    z = np.array([0.0, 4.0, 1.0, 0.0, 3.0, 0.0, 1.0, 0.0, 4.0])
    for counts, expected in (([1, 1], [1, 0, 1, 0]), ([2, 1], [2, 1, 0, 1])):
        v, reuse = solve(decoder, z, rows, np.array(counts), {})
        assert not reuse and v["picks"] == expected
        assert solve(decoder, z, rows, np.array(counts), v) == (v, 1)
    v, _ = solve(decoder, z, rows, np.array([2, 2]), {})
    assert v["failure"] == "infeasible"
