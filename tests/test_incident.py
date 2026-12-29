import pytest
import torch

from experiments.structure.incident import Objective


@pytest.mark.parametrize("arm", ["repeat", "address", "incident"])
def test_exact_sum_and_gradient(arm):
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    # A single pair option can encode multiple parallel stitches.
    y = torch.tensor(
        [[0, 2, 4, 6], [1, 3, 5, 7], [1, 3, 5, 8], [1, 3, 5, 8], [1, 2, 5, 6]]
    )
    o = Objective(
        keys, [2, 2, 2, 3], y, [2] * 4, torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7])
    )
    assert o.typed.sizes == [4, 3] and o.address.sizes == [3, 2]
    i = torch.tensor([4, 1, 0])
    z = torch.linspace(-4, 6, 27, dtype=torch.double).reshape(3, 9).requires_grad_()
    fast = o.loss(z, i, arm)
    local = torch.stack(
        [torch.logsumexp(z[:, j:k], 1) for j, k in [(0, 2), (2, 4), (4, 6), (6, 9)]], 1
    ) - z.gather(1, y[i])
    if arm == "repeat":
        aux = local.sum(1) + local[:, -1]
    else:
        scores = z
        t = y
        if arm == "address":
            scores = torch.cat(
                (z[:, :7], torch.logsumexp(z[:, 7:], 1, keepdim=True)), 1
            )
            t = o.parent[y]
        aux = 0.0
        for ids in ([0, 2, 3], [1, 3]):
            patterns = sorted(set(map(tuple, t[:, ids].tolist())))
            aux = (
                aux
                + torch.logsumexp(
                    torch.stack([scores[:, list(opt)].sum(1) for opt in patterns]), 0
                )
                - scores.gather(1, t[i][:, ids]).sum(1)
            )
    exact = 0.5 * (local.sum(1) + aux).mean()
    assert torch.allclose(fast, exact, atol=1e-10, rtol=0)
    assert torch.allclose(
        torch.autograd.grad(fast, z)[0],
        torch.autograd.grad(exact, z)[0],
        atol=1e-10,
        rtol=0,
    )
