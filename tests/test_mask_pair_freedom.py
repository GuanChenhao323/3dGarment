from itertools import combinations

import numpy as np
import pytest
from mask_pair_freedom import Limit, covers, unique


def test_exact_against_subsets():
    rng = np.random.default_rng(1212)
    for n in (2, 4, 6, 8):
        for _ in range(20):
            opts = []
            for _ in range(10):
                width = 2 if n == 2 or rng.random() < 0.8 else 4
                mask = sum(1 << int(j) for j in rng.choice(n, width, replace=False))
                opts.append((mask, int(rng.integers(7)), rng.normal(size=2)))
            choices = []
            for k in range(1, n // 2 + 1):
                for subset in combinations(range(len(opts)), k):
                    bits = groups = 0
                    for j in subset:
                        m, g, _ = opts[j]
                        if bits & m or (groups >> g) & 1:
                            break
                        bits |= m
                        groups |= 1 << g
                    else:
                        if bits == (1 << n) - 1:
                            choices.append((subset, groups))
            _, sol = covers(n, opts)
            if not choices:
                assert sol is None
                continue
            num, possible, must, best = sol
            assert num == len(choices)
            assert possible == sum(
                1 << j for j in set().union(*(s for s, _ in choices))
            )
            assert must == int(np.bitwise_and.reduce([g for _, g in choices]))
            for k, (score, selected) in enumerate(best):
                assert any(set(selected) == set(s) for s, _ in choices)
                assert score == pytest.approx(
                    max(sum(opts[j][2][k] for j in s) for s, _ in choices)
                )


def test_group_projections():
    options = [(0, [(1, 3, 0)]), (0, [(1, 3, 2)]), (0, [(1, 3, 1)]), (0, [(2, 3, 0)])]
    assert unique(options, 3, 1) == (True, True, True, False)
    assert unique(options, 7, 1) == (True, True, False, False)
    assert unique(options, 15, 1) == (True, False, False, False)
    assert unique(options, 15, 0) == (False,) * 4
    assert covers(4, [(3, 0, (0.0, 0.0)), (12, 0, (0.0, 0.0))])[1] is None
    with pytest.raises(Limit):
        covers(2, [(3, 0, (0.0, 0.0))], 1)
