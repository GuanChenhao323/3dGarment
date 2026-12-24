import itertools
import math

import pytest
import torch

from experiments.structure.fit_neural_gather_count import Count, features, grid, pack


def test_base_by_exhaustion():
    p = [[0.2, 0.15, 0.65], [0.5, 0.3, 0.2], [0.35, 0.33, 0.32]]
    best = [-math.inf] * 4
    for states in itertools.product(range(3), repeat=3):
        k = sum(bool(s) for s in states)
        best[k] = max(
            best[k], math.fsum(math.log(u[s]) for s, u in zip(states, p, strict=True))
        )
    a, b = grid(p)
    assert b.tolist() == pytest.approx([v - max(best) for v in best])
    assert a.shape == (4, 14) and b.argmax().item() == 1


def test_padding_and_arms():
    v, raw = pack([grid([]), grid([[0.4, 0.2, 0.4]])])
    x = torch.randn(2, 1440, dtype=torch.double)
    net = Count().double()
    assert torch.isneginf(raw[0, 1]) and raw.argmax(1).tolist() == [0, 0]
    for k in ("context", "shift", "aligned"):
        assert torch.equal(raw, net(v, raw, features(k, x)))
    assert torch.equal(features("shift", x)[0], x[1])
    assert not features("context", x).any()
