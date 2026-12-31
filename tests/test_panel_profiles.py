from collections import defaultdict

import numpy as np
import pytest

from experiments.structure import panel_profiles as p


def test_names_and_isolates():
    d = p.degrees(
        ({"a": 3, "b": 4, "c": 5}, [(("a", 0), ("a", 2), 1), (("a", 1), ("c", 1), 0)])
    )
    assert d == {"a": 3, "b": 0, "c": 1}
    r = p.compare(d, {"c": 1, "d": 3})
    assert r["positive"] and not any(
        r[k] for k in ("profile", "isolated", "degree", "slots")
    )
    r = p.compare(d, {"c": 3, "a": 1, "b": 0})
    assert r["slots"] and r["profile"] and not r["degree"]
    with pytest.raises(ValueError):
        p.degrees(({"a": 3}, [(("a", 0), ("a", 0), 0)]))


def test_within_sizes():
    rows = [(1, 1)] * 4 + [(0, 2)] + [(2, 2)] * 3 + [(1, 3)] * 2 + [(0, 0, 4)]
    weights = p.schedules(rows)
    a, b = weights["rare"], weights["permuted"]
    group = defaultdict(list)
    for i, r in enumerate(rows):
        group[p.stratum(r)].append(i)
    assert not np.array_equal(a, b)
    for ids in group.values():
        assert sorted(a[ids]) == sorted(b[ids])
        assert np.isclose(sum(a[ids]), len(ids))
    assert np.isclose(a[4], 2 * a[0]) and a[-1] == 1
    assert p.exposure(rows, weights)["stats"]["profiles"] == 5
