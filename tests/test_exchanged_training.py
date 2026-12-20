import numpy as np
import pytest
from propose_bundle_graphs import Search

from experiments.structure.exchanged_training import exchange, indicators, ridge


def test_balanced_exchanges():
    # Two independent triangular pairs can change their number of occupied edges.
    keys = [(k,) for k in "abcd"] + [("a", "b"), ("c", "d")]
    vocab = [[(), (1, 0, 0), (1, 1, 0)] for _ in range(4)] + [
        [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 1))] for _ in range(2)
    ]
    dec = Search(keys, vocab)
    y = dec.offsets[:-1] + np.array([[1] * 6, [2] * 6])
    u, v, swaps = exchange(dec, y, 2 * y, np.arange(36) // 2)
    assert len(swaps) == 1
    assert np.array_equal(v, 2 * u)
    assert np.array_equal(u.sum(0), y.sum(0))
    assert np.all((y != u).sum(1) == 3)
    assert not set(map(tuple, dec.codes[u])) & set(map(tuple, dec.codes[y]))


def test_centered_displacement():
    ids = np.array([[0, 3], [1, 2], [0, 2], [1, 3]])
    a = indicators(ids, 4)
    x = np.array([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    w = ridge(ids, x, 4)
    assert np.allclose(w, ridge(ids, x + 2, 4))
    assert np.allclose((a[1] - a[0]) @ w, (a[1] - a[2] + a[2] - a[0]) @ w)
    with pytest.raises(ValueError):
        indicators(np.array([[0, 0]]), 2)


def test_short_prefix_and_anonymous_exposure():
    import torch

    from experiments.structure.evaluate_exchange import anonymous
    from experiments.structure.exchanged_training import augmented

    keys = [(k,) for k in "abcd"] + [("a", "b"), ("c", "d")]
    vocab = [[(), (1, 0, 0), (1, 1, 0)] for _ in range(4)] + [
        [(), ((0, 0, 0),), ((0, 0, 0), (1, 1, 1))] for _ in range(2)
    ]
    dec = Search(keys, vocab)
    y = torch.tensor(dec.offsets[:-1] + np.array([[1] * 6, [2] * 6]))
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]])
    v, _, recipe = augmented(dec, y, y, torch.arange(18), x)
    assert torch.equal(v["static"], x[:2]) and recipe["info"]["changed"] == 2
    add, includes = anonymous(dec)
    a, b = recipe["catalog"]
    add(a)
    assert a != b and includes(b) and not includes(dec.codes[y[0].numpy()])


def test_all_closest_positive_and_nonempty():
    from experiments.structure.exchange_displacements import closest, measure

    d = np.array([0, 2, 1, 2, 0, 4])
    assert list(closest(d, np.array([1, 1, 0, 1, 1, 1], dtype=bool))) == [1, 3]
    assert not len(closest(d, d == 0))
    x = np.array([1.0, 0.0])
    assert measure(x, 2 * x) == (1, 1.0, 1.0)
    assert measure(x, -x) == (0, -1.0, 4.0)
    assert measure(x, x * 0) is None
