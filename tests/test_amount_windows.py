import itertools

import pytest
from cover_amount_windows import K, centers, proposals


def test_optimal_by_enumeration():
    for n in range(1, 14):
        for radius in range(4):
            for k in range(1, min(5, n) + 1):
                law = [(i * 23 + 5) % 11 for i in range(n)]

                def score(ids, law=law, radius=radius):
                    return sum(
                        v
                        for j, v in enumerate(law)
                        if min(abs(j - a) for a in ids) <= radius
                    )

                got = centers(law, radius, k)
                assert len(set(got)) == len(got) <= k
                assert min(got) >= 0 and max(got) < n
                assert score(got) == max(
                    map(score, itertools.combinations(range(n), k))
                )


def test_reject_bad_scales():
    for d in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            proposals([1 / K] * K, d)
    assert proposals([1] + [0] * (K - 1), 2000)["1"] == [1.1]


def test_signed_outcomes():
    from audit_amount_windows import classify

    assert classify(2, 1) == "hit"
    assert classify(-4, 2) == "cancel"
    assert classify(4, 4) == "both"
    assert classify(-4, -1) == "amount"
    assert classify(1, 4) == "solver"
    assert classify(2, 2) == "sum"


def test_expand_and_coupling():
    from couple_amount_windows import expand, measure
    from draw_amount_quantiles import LISTS, permutation

    assert expand([1, 2]) == [1, 1, 2, 2, 2]
    assert expand([1, 2, 3]) == [1, 1, 2, 3, 3]
    u = {"rank": 7, "rules": {"learned": [["gather", 1, 1.5]] * 2}}
    for j in range(2):
        opts = [1.2, 1.4, 1.6, 1.8]
        for group, order in (("aligned", range(4)), ("shuffled", permutation(7, j))):
            for name, i in zip(LISTS[group][1:], order, strict=True):
                u["rules"].setdefault(name, []).append(["gather", 1, opts[i]])
    items = [(j, 1, ["gather", None, None, t], 200) for j, t in enumerate([1.2, 1.8])]
    w = {"proposals": [{"windows": {"5": [1.2, 1.8]}}] * 2}
    r = measure(items, u, w)
    assert all(v["local"] == 2 for v in r.values())
    assert r["windows_aligned"]["full"] == r["quantiles_aligned"]["full"] == 0
    assert r["windows_aligned"]["whole"] == 1
