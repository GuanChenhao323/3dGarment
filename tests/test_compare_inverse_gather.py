import numpy as np
import pytest
from compare_inverse_gather import GRID, choose, compare, observations


def test_higher_predicted_probability_can_miss_reference():
    w = np.zeros_like(GRID)
    w[[1, 128, 253]] = [0.4, 0.25, 0.35]
    r = choose(w, 200.0)
    ratios = {**r, "independent": 2.0, "program_fixed": 1.1}
    data = observations({"donor_mm": 200.0, "weights": w}, r["median"], ratios)
    assert data[0, 0] == 1 and data[1, 0] == 0 and data[1, 1] > data[0, 1]
    with pytest.raises(ValueError):
        observations(
            {"donor_mm": 200.0, "weights": w}, r["median"], {**ratios, "window": 1.1}
        )


def test_clustered_summary_resamples_cases():
    a = np.zeros((4, 3))
    a[1, 0] = 1.0
    rows = compare([[a, a], [a * 0]])
    v = next(r for r in rows if r["control"] == "median" and r["metric"] == "within")
    assert (v["designs"], v["n"], v["mean"], v["lo"], v["hi"]) == (
        2,
        3,
        666667,
        0,
        1000000,
    )
