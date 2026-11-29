import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_material_ambiguity import envelope


def test_continuous_bounds_attained_by_explicit_feed_sequences():
    short = 7
    paths = np.asarray([[0, *np.cumsum(s)] for s in product((1, 2), repeat=short)])
    for long in range(short, 2 * short + 1):
        candidates = paths[paths[:, -1] == long]
        lo, hi = envelope(np.arange(short + 1), short, long)
        np.testing.assert_equal(lo, candidates.min(axis=0))
        np.testing.assert_equal(hi, candidates.max(axis=0))
        assert np.any(np.all(candidates == lo, axis=1))
        assert np.any(np.all(candidates == hi, axis=1))
        assert np.max(hi - lo) == min(long - short, 2 * short - long)


@pytest.mark.parametrize("x,short,long", [(3, 2, 4), (1, 3, 2), (1, 3, 7)])
def test_impossible_sewing_maps_rejected(x, short, long):
    with pytest.raises(ValueError):
        envelope(x, short, long)
