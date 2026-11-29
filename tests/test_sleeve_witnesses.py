import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_visible_repairs import pair
from fit_bilateral_sleeve_factors import posterior_factors
from transfer_sleeve_witnesses import cap_edges, policies


@pytest.mark.parametrize(
    ("target_ratio", "donor_ratio", "other_halves", "expected"),
    [
        (1.25, 1.40, (1.40, 1.40), 1.40),
        (1.40, 1.25, (1.40, 1.40), 1.40),
        (1.25, 1.40, (1.25, 1.40), 1.25),
    ],
)
def test_two_other_halves_compare_the_target_hypotheses(
    target_ratio, donor_ratio, other_halves, expected
):
    obj = {"stitches": []}
    labels = {}
    for side, half, measured in (
        ("left", "f", 1.35),
        ("right", "f", donor_ratio),
        ("left", "b", other_halves[0]),
        ("right", "b", other_halves[1]),
    ):
        a, b = [f"{side}_sleeve_{half}", 0], [f"{side}_{half}torso", 0]
        obj["stitches"].append([a, b, False, 100 * measured, 100])
        factor = target_ratio if (side, half) == ("left", "f") else measured
        labels[pair(a, b)] = [["gather", a, b, factor]]
    group = cap_edges(obj)
    with patch(
        "transfer_sleeve_witnesses.bilateral", return_value={"quieter_peer": {}}
    ):
        out, _ = policies(group, ("left", "f"), obj, labels, {})
    assert out["target_witnessed"][3] == expected
    assert out["witnessed"][3] == target_ratio
    assert out["quiet_target_witnessed"][3] == target_ratio


@pytest.mark.parametrize(
    "observed, expected, asymmetric",
    [([1.8, 1.4, 1.4, 1.4], 1.4, False), ([1.8, 1.8, 1.4, 1.4], 1.8, True)],
)
def test_bilateral_model_distinguishes_one_damaged_segment_from_side_specific_design(
    observed, expected, asymmetric
):
    grid = np.linspace(np.log(1.1), np.log(2.5), 512)
    fit = {
        "grid": grid,
        "prior": np.full(len(grid), 1 / len(grid)),
        "p_shared": 0.9,
        "noise": [{"center": 0, "scales": [0.003, 0.08], "weights": [0.9, 0.1]}],
    }
    factors, p = posterior_factors(observed, 0, fit)
    assert (p > 0.5) == asymmetric
    assert abs(factors["mixture_model"] - expected) < 0.02
    withheld = posterior_factors(observed, 0, fit, omit_target=True)
    changed = [1.12, *observed[1:]]
    assert posterior_factors(changed, 0, fit, omit_target=True) == withheld
    assert posterior_factors(changed, 0, fit) != (factors, p)
