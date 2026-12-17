import numpy as np
from count_conditioning import Search, counts, shape, solve


def test_conditioning_counts_loops_once_and_leaves_parent_intact():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0)],
        [(), (1, 0, 0)],
        [(), ((0, 1, 0),)],
        [(), ((0, 0, 0),)],
    ]
    d = Search(keys, vocab)
    costs = d.costs(np.zeros(len(d.ind)))
    b = d.unpack(d.offsets[:-1] + [2, 0, 1, 0], *costs)
    assert counts(shape(b["actions"])) == (1, 1)
    assert solve(d, b, costs, (1, 1)) is b
    assert counts(shape(solve(d, b, costs, (2, 1))["actions"])) == (2, 1)
    assert solve(d, b, costs, (2, 2)) == {"failure": "exhausted"}
