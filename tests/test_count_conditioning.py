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


def test_solution_limit_is_counted_but_unexpected_errors_propagate(monkeypatch):
    import count_conditioning as cc
    import pytest

    d = Search([("a",), ("a", "a")], [[(), (1, 1, 0)], [(), ((0, 1, 0),)]])
    costs = d.costs(np.zeros(len(d.ind)))
    b = d.unpack(d.offsets[:-1] + [1, 1], *costs)
    message = "HiGHS Status 16: Solution limit reached"

    def stop(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(cc.Search, "next_plan", stop)
    assert solve(d, b, costs, (2, 1)) == {"failure": "solution_limit"}
    message = "different failure"
    with pytest.raises(RuntimeError, match="different failure"):
        solve(d, b, costs, (2, 1))
