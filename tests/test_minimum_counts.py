import itertools

import numpy as np
import pytest
from minimum_counts import bound, minimum


def test_small_exact_covers_match_exhaustive_listing():
    rng = np.random.default_rng(1212)
    for n in range(1, 9):
        for _ in range(10):
            cuts = [
                set(rng.choice(n, size=rng.integers(1, n + 1), replace=False).tolist())
                for _ in range(12)
            ]
            expected = next(
                s
                for k in range(n + 1)
                for s in itertools.combinations(range(n), k)
                if all(set(s) & x for x in cuts)
            )
            assert minimum(cuts) == expected


def test_lexicographic_minimum_and_region_costs():
    assert minimum([{1, 3}, {2, 4}]) == (1, 2)
    cuts = [{0}, {1}, {6, 7}]
    assert bound(cuts, 1) == (0, 1, 6)
    assert bound(cuts, 4) == (0, 1)
    assert minimum([]) == ()
    with pytest.raises(ValueError):
        minimum([set()])
