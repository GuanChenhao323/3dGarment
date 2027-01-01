import numpy as np
import pytest
import torch

from experiments.structure.fit_panel_tail import assignment, charge, risk


def test_exact_charges_and_gradients():
    keys = [("a",), ("b",), ("c",), ("a", "a"), ("a", "b"), ("b", "c")]
    owners, used, _ = assignment(
        keys, np.array([[True, True, False, True, True, False]])
    )
    z = torch.tensor([[3.0, 1.0, 2.0, 4.0, 6.0, 8.0]], requires_grad=True)
    bills = charge(z, owners["incident"], 3)
    assert bills.tolist() == [[10, 4, 0, 10]]
    loss = risk(z, owners["incident"], used)
    assert loss.item() == 27
    loss.backward()
    assert z.grad.tolist() == [[1.5, 0.5, 1.0, 1.5, 1.0, 1.0]]


def test_weight_conservation_and_tie_order():
    keys = [(i,) for i in range(5)]
    o, u, _ = assignment(keys, np.ones((1, 5), dtype=bool))
    z = torch.ones(1, 5, requires_grad=True)
    loss = risk(z, o["incident"], u)
    assert loss.item() == 5
    loss.backward()
    assert z.grad.tolist() == [[1.75, 1.75, 0.5, 0.5, 0.5]]


def test_permutation_holds_panel_degrees_and_absences():
    keys = [(i,) for i in range(6)] + [(i, j) for i in range(5) for j in range(i, 5)]
    a = np.ones((9, len(keys)), dtype=bool)
    a[:, 5] = False
    o, _u, t = assignment(keys, a)
    assert t["affected"] == 9 and t["moved"] > 0
    assert torch.equal(
        charge(torch.ones(a.shape), o["incident"], 6),
        charge(torch.ones(a.shape), o["permuted"], 6),
    )
    assert torch.equal(o["incident"][:, :6], o["permuted"][:, :6])
    assert torch.equal(
        (o["incident"][:, :, 0] == o["incident"][:, :, 1]),
        (o["permuted"][:, :, 0] == o["permuted"][:, :, 1]),
    )
    a[0, 1] = False
    with pytest.raises(ValueError):
        assignment(keys, a)
