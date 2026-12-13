import pytest
import torch
from anonymous_pattern import CLOSE, FREE, NEXT, OPEN
from decode_unique_panel import restrict, trie


def test_literal_prefix():
    table, known = trie({10: (OPEN, CLOSE, FREE), 11: (OPEN, CLOSE, FREE, FREE)})
    node = 0
    for k in (OPEN, CLOSE, FREE):
        node = table[node, k]
    assert known[node]
    assert known[table[node, FREE]] and not known[table[node, OPEN]]
    assert table[node, NEXT] == 0 and table[node, 10] == 0
    assert table[1, OPEN] == 1


def test_filter():
    mask = torch.ones((2, 12), dtype=torch.bool)
    k = torch.tensor([True, False])
    a = restrict(mask.clone(), "unique", k)
    assert not a[0, NEXT] and a[1, NEXT] and a[:, FREE].all()
    b = restrict(mask.clone(), "closed", k)
    assert not b[:, [OPEN, CLOSE, FREE]].any() and b[:, 10:].all()
    with pytest.raises(ValueError):
        restrict(mask, "edge", k)
