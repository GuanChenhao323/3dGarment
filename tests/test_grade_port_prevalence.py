from fractions import Fraction
from itertools import product

import pytest

from experiments.structure import grade_port_prevalence as z


def test_scalar_support_including_single_tie():
    # The middle candidate can win only where both rivals tie it.
    assert z.interval([4, 2, 0], [8, 4, 0], 1) == [[1, 2], [1, 2]]
    assert z.interval([4, 1, 0], [8, 4, 0], 1) is None
    for v in product(range(-1, 2), repeat=6):
        a, b = v[:3], v[3:]
        for j in range(3):
            r = z.interval(a, b, j)
            for x in [Fraction(i, 8) for i in range(9)]:
                y = [p - q * x for p, q in zip(a, b, strict=True)]
                assert bool(r and Fraction(*r[0]) <= x <= Fraction(*r[1])) == (
                    y[j] == max(y)
                )


def test_evidence_and_invariance():
    _, z1 = z.evidence([1, 0, 0], [2, 4, 0], [1, 5, 1], 1, 1, 0)
    assert z1["only_residual"] and z1["reversal"] and z1["recovered"]
    with pytest.raises(ValueError, match="Isomorphic"):
        z.evidence([1, 1], [2, 4], [1, 1], 0, 0, 0)
