import itertools

import numpy as np
import pytest
import torch
from propose_bundle_graphs import Search

from experiments.structure.both_cover import Conditional
from experiments.structure.both_loss import Objective


def example():
    keys = [(0,), (1,), (0, 0), (0, 1)]
    vocab = [
        [(), (0, 0, 0, 0), (1, 1, 0, 0), (0, 0, 1, 0), (1, 1, 1, 0)],
        [(), (0, 0, 0, 0), (1, 0, 0, 0)],
        [(), ((0, 1, 0),)],
        [(), ((2, 0, 1),)],
    ]
    return Search(keys, vocab)


def test_cover_matches_enumeration():
    s = example()
    solver = Conditional(s)
    legal = []
    for ids in itertools.product(
        *[range(a, b) for a, b in zip(s.offsets[:-1], s.offsets[1:], strict=True)]
    ):
        d = s.A @ np.isin(s.ind, ids).astype(float)
        if (d >= s.lo).all() and (d <= s.hi).all():
            legal.append(list(ids))
    assert len(legal) == 4
    for seed in range(12):
        z = np.random.default_rng(seed).normal(size=len(s.ind))
        norm = np.logaddexp.reduceat(z, s.offsets[:-1])
        for roster in [None, np.array([True, False]), np.array([True, True])]:

            def score(ids, roster=roster, z=z, norm=norm):
                a, b, *_ = np.array(ids) != s.offsets[:-1]
                if roster is not None and list(roster) != [a, b]:
                    return np.inf
                return (norm - z[ids])[[True, True, a, a and b]].sum()

            v = solver.solve(z, roster)
            assert v["conditional_nll"] == pytest.approx(
                min(map(score, legal)), abs=1e-6
            )
    assert "failure" in solver.solve(z, np.array([False, True]))


def test_no_gradient_for_unavailable_bundle():
    s = example()
    y = torch.tensor([[2, 5, 9, 10], [2, 6, 9, 10], [4, 7, 9, 11]])
    obj = Objective(
        s.keys, s.vocab, list(map(len, s.vocab)), y, torch.arange(len(s.ind))
    )
    assert obj.counts == {"positive": 4, "omitted": 1, "retained_empty": 1}
    z = torch.zeros((3, len(s.ind)), requires_grad=True)
    idx = torch.arange(3)
    base = obj.loss(z, idx, "joint")
    value = obj.loss(z, idx, "both")
    assert float((base - value).detach()) == pytest.approx(np.log(2) / 3, abs=1e-6)
    value.backward()
    assert (z.grad[0, -2:] == 0).all()
    assert z.grad[1, -1] > 0 and z.grad[2, -1] < 0
