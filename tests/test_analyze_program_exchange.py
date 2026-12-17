from collections import Counter
from fractions import Fraction
from itertools import permutations, product

import numpy as np
import pytest
from analyze_program_exchange import METRICS, distribution, groups, stat, tail


def totals(a):
    return [
        int(a[np.arange(len(a)), list(order)].sum())
        for order in permutations(range(len(a)))
    ]


def test_exact_primary_and_hungarian_match_enumeration():
    rng = np.random.default_rng(32)
    blocks = [rng.integers(4, size=(n, n)) for n in [1, 2, 3, 5]]
    for a in blocks:
        assert distribution(a) == Counter(totals(a))
    all_sums = [sum(z) for z in product(*map(totals, blocks))]
    diag, mean, lo, hi, n = stat(blocks)
    assert mean == Fraction(sum(all_sums), len(all_sums))
    assert (lo, hi) == (min(all_sums), max(all_sums))
    assert n == sum(len(set(totals(a))) > 1 for a in blocks)
    mc, exact = tail(blocks)
    assert exact == Fraction(sum(v >= diag for v in all_sums), len(all_sums))
    assert abs(mc / 10000 - float(exact)) < 0.025


def test_constant_assignment_totals_include_all_ties():
    a = np.array([[1, 2], [2, 3]])
    assert stat([a]) == (4, 4, 4, 4, 0)
    assert tail([a]) == (10000, 1)


def test_shared_donor_labels_and_order():
    g = {"1": ["a", "b", "b"], "2": ["b", "a", "a"]}
    rows = [
        {
            "rank": i,
            "donors": g,
            "scores": {
                "a": dict.fromkeys(METRICS, i),
                "b": dict.fromkeys(METRICS, 2 * i),
            },
        }
        for i in (2, 1)
    ]
    _, a = groups(rows)[0]
    assert a[:, :, 0, 0].tolist() == [[1, 2], [2, 4]]
    assert a[:, :, 1, 0].tolist() == [[2, 1], [4, 2]]
    assert tail([a[:, :, :, 0].sum(2)])[1] == 1
    rows[0]["donors"] = {**g, "2": ["a", "a", "a"]}
    with pytest.raises(ValueError):
        groups(rows)
