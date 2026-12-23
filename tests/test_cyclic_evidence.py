import numpy as np
import pytest

from experiments.structure import cyclic_evidence as c


def test_state_mass_ignores_type_and_start():
    a = (("line", "b", 1, 0, 3), ("line", "", 0, 0, 0))
    b = (("curve", "", 0, 0, 0), ("line", "b", 1, 0, 0))
    d = (("line", "", 0, 0, 0),)
    opts = [("p", v) for v in (a, b, d)]
    raw = {k: [j] for j, k in enumerate(opts)}
    w = np.array([[0.2, 0.3, 0.1, 0.4], [0.4, 0.6, 0.1, -0.1]])
    y = c.pooled(raw, w, opts)
    assert np.allclose(y, [[0.1, 0.1, -0.3], [1.1, 1.1, 0.2]])
    raw[opts[0]].append(2)
    with pytest.raises(ValueError):
        c.pooled(raw, w, opts)


def test_budget_relaxation_preserves_anchor_and_ties():
    cycles = [0, 1, 1, 2, 3]
    states = [[0, 1, 2, 3, 5], [4, 6]]
    prices = [0, 7, 7, 8, 3, 1, 2]
    assert c.expanded(cycles, states, prices, {0}, 2) == [0, 3, 4]
    assert c.expanded(cycles, states, prices, {0}, 3) == [0, 1, 3, 4]
