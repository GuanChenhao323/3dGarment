from collections import Counter

import torch

from experiments.structure.recurring_structures import (
    Share,
    membership,
    signature,
    swap,
)


def test_signed_local_key():
    k = ("a", "b")
    x = signature(k, [(1, 2, 0), (2, 4, 3)], [1, 5])
    assert x == signature(("c", "d"), [(3, 2, 2), (4, 4, 1)], [2, 6])
    assert x == signature(("c", "d"), [(4, 2, 0), (6, 3, 1)], [2, 5])
    assert x != signature(k, [(1, 2, 1), (2, 4, 3)], [1, 5])
    assert x != signature(k, [(1, 2, 0), (2, 4, 3)], [1, 3])
    assert [swap(swap(i)) for i in range(7)] == list(range(7))
    assert signature(("q", "q"), [(2, 5, 1)], [2]) != signature(
        ("q", "q"), [(2, 4, 1)], [2]
    )


def test_peer_transfer_excludes_entire_decision():
    z = torch.tensor([[1.0, 2.0, 6.0, 3.0, 8.0]], requires_grad=True)
    a = Share([0, 0, 1, 2, 2], [1, 1, 1, 1, 2])
    y = a(z)
    assert torch.allclose(y, torch.tensor([[3.25, 4.25, 7.0, 4.5, 8.0]]))
    y[0, 0].backward()
    assert torch.allclose(z.grad, torch.tensor([[1.0, 0.0, 0.25, 0.25, 0.0]]))


def test_control_preserves_class_counts():
    meta = {
        "keys": [["a"], ["b"]],
        "vocab": [[[], [1], [1, 0]], [[], [1, 0], [0, 1]]],
        "width": [3, 3],
        "parent": list(range(6)),
        "bank": [[]] * 6,
    }
    g, a = membership(meta, "directed")
    h, b = membership(meta, "permuted")
    assert g == h
    assert Counter(zip(g, a)) == Counter(zip(h, b))
    assert a[0] == b[0] and a[3] == b[3] and a[0] != a[3]
