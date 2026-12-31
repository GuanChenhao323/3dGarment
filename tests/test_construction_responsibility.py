import torch

from experiments.structure.construction_responsibility import evidence, summarize


def test_posterior_thresholds():
    z = torch.zeros(100, 3, dtype=torch.float64)
    r = summarize(z, "shared", 0, "typed")
    assert r["ties"] == 100 and r["weak"] and r["mass_milli"] == 50000
    z[:, 2] = 10
    r = summarize(z, "shared", 18, "typed")
    assert r["one_sided"] and r["plus"] == r["high"] == 100
    assert summarize(z, "shared", 18, "structure")["weak"]
    z[:50, 2] = -10
    r = summarize(z, "shared", 18, "typed")
    assert r["low"] == r["high"] == 50 and not r["one_sided"] and not r["weak"]


def test_marginal_versus_conditional_evidence():
    p = torch.tensor(
        [[[0.5, 0.5, 0.1, 0.3, 0.6]], [[0.2, 0.8, 0.4, 0.2, 0.4]]], dtype=torch.double
    )
    parts = evidence(
        p.log(),
        torch.tensor([[1, 2]]),
        torch.tensor([[1, 2]]),
        torch.tensor([0, 1, 2, 2, 3]),
        4,
        torch.tensor([True, False]),
    )
    torch.testing.assert_close(parts.exp(), p.new_tensor([[1.6, 1.5, 4 / 1.5]]))
