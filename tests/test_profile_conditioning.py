import numpy as np
import pytest
from profile_conditioning import Search, profile, shape, signature_key, solve


def test_histogram_distinguishes_absence_loop_and_isolated():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0)],
        [(), (1, 0, 0), (0, 0, 0)],
        [(), ((0, 1, 0),)],
        [(), ((0, 0, 0),)],
    ]
    d = Search(keys, vocab)
    costs = d.costs(np.zeros(len(d.ind)))
    b = d.unpack(d.offsets[:-1] + [1, 1, 0, 1], *costs)
    q = solve(d, b, costs, (0, 2))
    assert signature_key(shape(q["actions"])) == (0, 2)
    assert solve(d, b, costs, (0, 4)) == {"failure": "exhausted"}
    with pytest.raises(ValueError):
        profile(d, (0, 1))
