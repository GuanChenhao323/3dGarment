import numpy as np
import pytest


def test_competition():
    torch = pytest.importorskip("torch")
    from experiments.structure.observed_graph_loss import Bank

    labels = torch.tensor([[0, 3], [1, 4], [1, 4], [2, 4], [0, 4]])
    bank = Bank(labels, np.array([0, 3]), np.array([0, 1, 1, 0, 1]))
    assert bank.rows == 4 and bank.count == 3
    assert bank.target.tolist() == [0, 2, 2, 2, 1]
    group = torch.tensor([0, 0, 0, 1, 1])
    z = torch.tensor(
        [[1.0, 2.0, 3.0, 0.0, 1.0], [5.0, 5.0, 5.0, 3.0, 3.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    ans = bank.scores(z, group)
    w = torch.stack([z[:, 1] + z[:, 4], z[:, 2] + z[:, 4]], 1)
    exact = (
        torch.stack(
            [z[:, 0] + z[:, 3], z[:, 0] + z[:, 4], torch.log(w.exp().mean(1))], 1
        )
        - (z[:, 0] + z[:, 3])[:, None]
    )
    torch.testing.assert_close(ans, exact)
    assert torch.autograd.gradcheck(lambda x: bank.scores(x, group), (z,))
