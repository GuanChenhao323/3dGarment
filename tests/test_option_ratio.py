import itertools

import numpy as np
import pytest
from propose_bundle_graphs import Search
from propose_option_ratio import profile, ratio


@pytest.mark.parametrize("mode", ["new", "base"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_exhaustive(mode, seed):
    s = Search(
        [("a",), ("b",), ("c",), ("a", "b"), ("a", "a"), ("b", "b")],
        [
            [(), (1, 1, 0), (1, 1, 0, 0)],
            [(), (1, 1, 0)],
            [(), (0, 0, 0)],
            [(), ((0, 0, 0), (1, 1, 1)), ((0, 0, 2), (1, 1, 3))],
            [(), ((0, 1, 0),)],
            [(), ((0, 1, 0),)],
        ],
    )
    cost, _ = s.costs(np.random.default_rng(seed).normal(size=len(s.ind)))
    pool = []
    for pick in itertools.product(*(range(len(v)) for v in s.vocab)):
        ids = s.offsets[:-1] + pick
        lhs = s.A @ np.isin(s.ind, ids)
        if np.all(lhs >= s.lo) and np.all(lhs <= s.hi):
            pool.append(ids)
    prev = [min(pool, key=lambda x: cost[x].sum())]
    while True:
        used = {profile(s, t) for t in prev}
        seen = set(np.concatenate(prev if mode == "new" else prev[:1]).tolist())

        def gain(t, seen=seen):
            return len(set(t) - seen)

        def objective(t):
            return (cost[t].sum() - cost[prev[0]].sum()) / gain(t)

        valid = [t for t in pool if profile(s, t) not in used and gain(t)]
        t, reason, steps = ratio(s, cost, prev, pool[:2], mode)
        if not valid:
            assert reason == "exhausted" and t is None
            break
        assert reason is None and abs(steps[-1]["residual"]) < 1e-6
        assert objective(t) == pytest.approx(min(map(objective, valid)))
        prev.append(t)
    assert len(prev) >= 3
