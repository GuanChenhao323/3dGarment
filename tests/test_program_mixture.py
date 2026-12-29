import math

import torch

from experiments.structure import program_mixture as model


def test_marginalization_and_mixed_designs():
    probs = torch.tensor(
        [[0.8, 0.2, 0.5, 0.1], [0.6, 0.4, 0.4, 0.2], [0.7, 0.3, 0.2, 0.2]]
    )
    weights = torch.tensor([[0.4, 0.2, 0.1, 0.3], [0.1, 0.3, 0.4, 0.2]])
    ids = torch.tensor([0, 0, 1])
    for key, p in (
        ("independent", (probs * weights[ids]).sum(1).prod()),
        (
            "shared",
            (probs[0] * probs[1] * weights[0]).sum() * (probs[2] * weights[1]).sum(),
        ),
    ):
        v = model.loss(weights.log(), probs.log(), ids, key)
        torch.testing.assert_close(v, -p.log() / 2)


def test_hierarchy_and_decoder():
    torch.manual_seed(37)
    parts = tuple(torch.randn(4, 4, k).log_softmax(-1) for k in (7, 21, 31))
    mass = model.distribution(parts)
    torch.testing.assert_close(mass.exp().sum(2), torch.ones(4, 4))
    labels = torch.tensor([[0, 0], [2, 20], [4, 0], [5, 11]])
    targets = mass[torch.arange(4), :, [0, 42, 44, 56]]
    torch.testing.assert_close(model.observed(parts, labels), targets)
    gate = torch.randn(4).log_softmax(0)
    paths, best, scores = model.decode(gate, mass)
    assert scores[best] >= scores[0]
    for path, v in zip(paths, scores, strict=True):
        actual = (gate.exp() * mass.exp()[torch.arange(4), :, path].prod(0)).sum().log()
        assert abs(float(actual) - v) < 1e-5


def test_boundaries_and_direction():
    lut = model.commands(model.representatives([[] for _ in range(31)]))
    assert len(lut) == 107
    assert lut[42] == ["ease", 1, 0.1] and lut[43] == ["gather", 0, 1.1]
    assert model.label(3, math.log(1.1)) == (3, 0)
    assert model.label(4, math.log(3)) == (6, 30)
    assert model.label(1, math.log(1.1)) == (1, 20)
