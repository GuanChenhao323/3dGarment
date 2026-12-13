"""Small cyclic layouts and constrained paths with known solutions."""

import math

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_ring_capacity import bounds, layout
from predict_graph_kernel import features_of, select, weights
from predict_panel_paths import arcs, assemble
from score_anonymous_beam import shape


def paired(a, b, flip=0):
    return [OPEN + flip] + [FREE] * a + [NEXT, CLOSE] + [FREE] * b + [END]


def test_flip_state_and_order_bit():
    x, y = paired(2, 3, 0), paired(3, 2, 1)
    assert not assemble([x, y], "typed")
    targets = {tuple(paired(2, 2, 0)), tuple(paired(3, 3, 1))}
    assert {tuple(r["actions"]) for r in assemble([x, y], "count")} == targets
    a = paired(2, 3, 2)
    assert not assemble([x, a], "typed")
    for mode in ("count", "typed"):
        paths = [x, paired(3, 2)]
        bank = {e for p in paths for e in arcs(p, mode)}
        new = assemble(paths, mode)
        assert len(new) == 2
        assert all(e in bank for row in new for e in arcs(row["actions"], mode))


def test_multiplicity_and_cyclic_features():
    g = shape(paired(3, 3))
    q = ({"a": 4, "b": 4}, [(("b", 3), ("a", 2), 0)])
    a, b = dict(features_of(g)), dict(features_of(q))
    assert a == b
    assert math.isclose(sum(v * v for v in a.values()), 1)
    assert dict(features_of(shape(paired(3, 3, 1)))) != a
    x = layout(shape(paired(2, 3)))
    assert not bounds([x, x], layout(g))["mix_masks"]
    y = layout(shape(paired(4, 4)))
    z = bounds([x, y], layout(shape(paired(2, 4))))
    assert z["mix_masks"] and not z["masks"]


def test_kernel_and_choice():
    x = torch.eye(32)
    a, b = weights(x, x[:2])
    assert np.allclose(a.sum(0), 1)
    gram = np.exp(2 * (np.eye(32) - 1))
    assert np.allclose((gram + 0.1 * np.eye(32)) @ b, gram[:, :2], atol=1e-5)
    picks = select([[-0.1, 0.4, 0.5], [-0.2, 0.1, 0.55], [-0.5, 0.9, 0.8]], 2)
    assert picks["hybrid_expanded"] == 0
    assert picks["ridge_expanded"] == 2
    assert picks["ridge_old"] == 1
