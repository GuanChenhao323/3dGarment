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
