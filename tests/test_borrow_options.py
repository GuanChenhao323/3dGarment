from itertools import product

import numpy as np
import pytest
from predict_borrow_options import choose
from propose_bundle_graphs import Search


@pytest.mark.parametrize("mode", ["one", "visual", "closed", "shift", "many"])
def test_one_common_source(mode):
    s = Search(
        [("a",), ("b",), ("c",), ("a", "a"), ("b", "b"), ("c", "c")],
        [[(), (1, 1, 0)]] * 3 + [[(), ((0, 1, 0),)]] * 3,
    )
    ids = [s.offsets[:-1] + (b + b) for b in product((0, 1), repeat=3) if any(b)]
    rows = np.stack([ids[1], ids[3]])
    menu = np.isin(s.ind, ids[0])
    # The two nearest designs each add a different loop.
    score = (s.ind % 2).astype(float)
    pred, common = choose(s, menu, rows, score, mode)
    want = {"many": 6, "closed": 2}.get(mode, 4)
    assert score[pred].sum() == want
    assert bool(common) == (want == 4)
    for seed in range(8):
        v = np.random.default_rng(seed).normal(size=len(score))
        pool = (
            [menu]
            if mode == "closed"
            else [menu | np.isin(s.ind, rows)]
            if mode == "many"
            else [menu | np.isin(s.ind, row) for row in rows]
        )
        pred, _ = choose(s, menu, rows, v, mode)
        assert v[pred].sum() == pytest.approx(
            max(v[x].sum() for x in ids if any(a[x].all() for a in pool))
        )
    same, _ = choose(s, menu, np.stack([ids[0]]), score, mode)
    assert np.array_equal(same, ids[0])
