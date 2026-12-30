import numpy as np
import pytest
from boundary_bundles import compile_actions

from experiments.structure.ordinal_cover import Ordinal, expand


def toy():
    keys = [("a",), ("b",), ("a", "b")]
    masks = [(), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    vocab = [masks, masks, [(), ((1, 1, 3),), ((0, 0, 0),)]]
    rows = np.array([[2, 6, 9], [3, 7, 9], [1, 5, 10]])
    return Ordinal(keys, vocab, rows)


def test_conditional_probability_and_variants():
    model = toy()
    assert model.info["ambiguous"] == 1
    np.testing.assert_allclose(
        np.bincount(model.mapping, weights=np.exp(model.logfreq)), 1
    )
    assert model.rank[-1] == [(), ((0, 0, 3),), ((1, 1, 3),), ((0, 0, 0),)]
    assert expand(("a", "a"), ((0, 1, 2),), {"a": (2, 6)}) == ((2, 6, 2),)
    with pytest.raises(ValueError):
        Ordinal(
            [("a",), ("a", "a")],
            [[(), (1, 0, 1)], [(), ((0, 1, 0),)]],
            np.array([[1, 3]]),
        )


def test_moving_endpoint_preserves_command():
    model = toy()
    ids, ranks, actual, r = model.transport([1, 2, 1])
    assert ids == [1, 2, 1] and actual["a", "b"] == ((0, 1, 3),)
    assert r == {"moved": 1, "outside": 1}
    assert compile_actions(ranks) != compile_actions(actual)
    bank = [[] for _ in range(11)]
    bank[9] = [[[3], [np.log(1.2)], 5]]
    bank[10] = [[[0], [0.0], 1]]
    scores = np.full(11, -50.0)
    scores[[1, 6, 9]] = 0
    for k in ("rank", "split"):
        plan = model.solve(scores, bank, scores, k)
        assert plan["picks"] == ids and plan["moved"] == 1
        assert plan["actions"] == compile_actions(actual)
        assert plan["operations"][0][0] == "gather"
