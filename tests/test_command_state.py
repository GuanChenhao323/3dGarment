import itertools

import numpy as np
import pytest
import torch

from experiments.structure import command_state as model


def test_training_matches_exhaustive_laws():
    torch.manual_seed(27)
    menus = torch.tensor([[[0, 1, -1], [1, 2, 3], [0, -1, -1]]])
    z = torch.randn(1, 5 * model.K, dtype=torch.double, requires_grad=True)
    w, p = model.distribution(z, menus)
    for independent in (False, True):
        total = 0.0
        for a, b in itertools.product(range(2), range(3)):
            x = p[0, :, 0, a].exp()
            y = p[0, :, 1, b].exp()
            q = w[0].exp()
            expected = (x @ q) * (y @ q) if independent else (x * y) @ q
            nll = model.loss(z, menus, torch.tensor([[a, b, 0]]), independent)
            torch.testing.assert_close(nll, -expected.log())
            nll.backward(retain_graph=True)
            total += float(expected.detach())
        assert total == pytest.approx(1)
    assert torch.isfinite(z.grad).all()


def test_exact_whole_program():
    rng = np.random.default_rng(42)
    for n in range(7):
        for _ in range(4):
            w = np.log(rng.dirichlet(np.ones(4)))
            menus = [np.log(rng.dirichlet(np.ones(1 + i % 4), 4)) for i in range(n)]
            pick, _ = model.best(w, menus)
            exact = min(
                itertools.product(*(range(v.shape[1]) for v in menus)),
                key=lambda v: (-model.value(w, menus, v), v),
            )
            assert pick == exact
    w = np.log(np.array([0.4, 0.35, 0.25]))
    m = np.log(np.array([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01]]))
    v = np.log(np.array([[0.99, 0.01], [0.01, 0.99], [0.01, 0.99]]))
    assert model.marginal(w, [m, v]) == (0, 1)
    assert model.best(w, [m, v])[0] == (0, 0)


def test_classes_preserve_pair_and_order():
    a = [[[1, 0], [], 2], [[0, 2], [], 1]]
    b = [a[1], a[0]]
    m = {
        "keys": [["a", "b"], ["a", "c"]],
        "vocab": [[[], [1], [2]], [[], [1]]],
        "bank": [[], a, b, [], a],
    }
    classes, ids = model.vocabulary(m)
    assert ids[1] == ids[2][::-1] and set(ids[1]).isdisjoint(ids[4])
    c, mask, y = model.targets(
        m, torch.tensor([[1, 3], [2, 4]]), torch.tensor([[2, 5], [3, 6]])
    )
    assert c == classes and y.tolist() == [[1, 0], [0, 0]]
    assert mask[0, 1].tolist() == [0, -1]
