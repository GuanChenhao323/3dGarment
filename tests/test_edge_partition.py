from itertools import product

import pytest


def test_signed_partition(monkeypatch):
    from pathlib import Path

    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from decode_boundary_bundles import Decoder

    from experiments.structure.edge_partition import Balance, normalize
    from experiments.structure.incident import pool

    # Empty, self-sewn or connected to the other panel. Two types for one link.
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    vocab = [[(), (1, 1), (1, 0)], [(), (1,)], [(), ((0, 1, 0),)], [(), ((0, 0, 1),)]]
    dec = Decoder(keys, vocab)
    parent = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 8])
    mat = torch.from_numpy(dec.A[dec.start :].toarray())[:, parent].double()
    g = torch.tensor(dec.groups)[parent]
    bal = Balance(mat)
    ids = torch.tensor(list(product(range(3), range(3, 5), range(5, 7), range(7, 10))))
    feasible = ids[(mat[:, ids].sum(-1) == 0).all(0)]
    assert len(feasible) == 4
    bal.check(feasible)
    with pytest.raises(ValueError):
        bal.check(ids)
    z = torch.randn(
        3, 10, dtype=torch.double, generator=torch.Generator().manual_seed(42)
    ).requires_grad_()

    def corrected(x):
        for _ in range(2):
            _norm, p = normalize(x, g, 4)
            x = bal.step(x, p)
        return x

    for init in (z, z * 0, z * 120):
        out = corrected(init)
        pre = pool(init, g, 4).sum(1)
        post = pool(out, g, 4).sum(1)
        target = init[:, feasible].sum(-1)
        assert torch.allclose(target, out[:, feasible].sum(-1))
        assert (post <= pre + 1e-9).all() and (
            post >= torch.logsumexp(target, 1) - 1e-9
        ).all()
        assert torch.allclose(
            pool(out, parent, 9) - pool(init, parent, 9), (out - init)[:, :9]
        )
    assert (pool(corrected(z), g, 4).sum(1) < pool(z, g, 4).sum(1)).all()
    assert torch.autograd.gradcheck(corrected, (z,))
