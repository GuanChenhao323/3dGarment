from pathlib import Path

import numpy as np
import pytest


def test_forest(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    torch = pytest.importorskip("torch")
    from experiments.structure import train_degree_forest as f

    keys = [("a",), ("b",), ("c",), ("a", "a"), ("a", "b"), ("a", "c"), ("b", "c")]
    vocab = [[(), (0, 0, 0), (1, 1, 0)]] * 3 + [[()]] * 4
    src = np.array([[0, 3, 6], [1, 4, 7], [2, 5, 8]])
    graph, target = f.tree(keys, vocab, src)
    assert graph["states"] == [[-1, 0, 2]] * 3
    assert graph["edges"] == [[0, 1], [0, 2]] and graph["candidates"] == 3
    assert target.tolist() == [[0, 0], [4, 4], [8, 8]]
    assert f.mutual(np.ones((2, 2))) == 0
    net = f.network(4, [9, 9])
    x = torch.zeros((3, 4))
    f.loss(net(x), target, [9, 9]).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    q = next(f.kernels(net, x, [9, 9]))
    assert q.min() > 0 and np.allclose(q.reshape(3, 2, 9).sum(2), 1)
