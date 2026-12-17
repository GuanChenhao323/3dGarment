import numpy as np
import pytest
from plan_neighbors import empirical
from profile_energy import penalty, tails


def test_risk_is_average_distance_to_neighbors():
    y = np.array(
        [[0, 2], [2, 0], [1, 1], [3, 0], [3, 1], [1, 0], [0, 0], [1, 2], [0, 2]]
    )
    train = np.stack([np.r_[a >= np.arange(1, 4), b >= np.arange(1, 3)] for a, b in y])
    p = tails(empirical(train, list(range(8))), [3, 2])
    counts = [4, 1]
    assert penalty(counts, p) == np.abs(counts - y[:8]).sum(1).mean()
    with pytest.raises(ValueError):
        empirical(train, [0] * 8)


def test_drawing_thresholds_are_jointly_required():
    from grade_neighbors import METHODS, decide

    scores = []
    for group in ("all", "novel"):
        for k, inc, oriented, exact in zip(
            ("joint", "profile", *METHODS),
            [6, 8, 9, 8, 9, 9, 10],
            [4, 6, 5, 5, 4, 5, 6],
            [177, 182, 172, 172, 172, 171, 180],
            strict=True,
        ):
            scores.append(
                {
                    "support": group,
                    "method": k,
                    "incidence": inc,
                    "oriented": oriented,
                    "exact": exact,
                }
            )
    assert [r["draw"] for r in decide(scores)] == [1, 0, 0, 0, 1]
