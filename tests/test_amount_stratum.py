import math

import pytest

from experiments.structure.amount_stratum import consistent


def test_exact_direction_magnitude():
    k = math.hypot(60, 40) / math.hypot(2, 1)
    consistent(["gather", 0, 1.5], 2, (60, 40), (2 * k, k))
    consistent(["gather", 1, 1.5], 0.5, (40, 60), (k, 2 * k))
    consistent(0, 1.0, (40, 40), (40, 40))


def test_rejects_other_treatments():
    for code, r, a, b in (
        (0, 2, (1, 1), (2, 1)),
        (["gather", 0, 2], 0.5, (2, 1), (1, 2)),
        (["gather", 0, 2], 2, (2, 1), (4, 2)),
        (["gather", 0, 2], 1.5, (2, 1), (2, 1)),
    ):
        with pytest.raises(ValueError):
            consistent(code, r, a, b)
