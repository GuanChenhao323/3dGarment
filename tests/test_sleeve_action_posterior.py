import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip(
    "assets.bodies.body_params", reason="Requires the GarmentCode environment"
)
from select_cap_repair_by_consequence import SleevePosterior, choose
from fit_bilateral_sleeve_factors import factor_densities
from grade_official_damage_decisions import grade


@pytest.mark.parametrize("shared", [0.0, 0.7, 1.0])
def test_joint_marginals_match_frozen_factor_model(shared):
    grid = np.linspace(np.log(1.1), np.log(2.5), 128)
    fit = {
        "grid": grid,
        "prior": np.ones(len(grid)) / len(grid),
        "p_shared": shared,
        "noise": [
            {"center": 0, "weights": [0.4, 0.6], "scales": [0.003, 0.06]},
            {"center": -0.01, "weights": [1.0], "scales": [0.12]},
        ],
    }
    obs = np.array([1.3, 1.32, 1.55, 1.49])
    p = SleevePosterior(obs, fit)
    for side in (0, 1):
        density = factor_densities(obs, 2 * side, fit)[-1]
        np.testing.assert_allclose(p.marginal[side], density / density.sum())
    initial = p.validity([(130, 100), (132, 100), (155, 100), (149, 100)])
    assert p.score(initial, initial)["risk"] == pytest.approx(0, abs=1e-12)
    after = initial.copy()
    after[:2] = False
    risk = p.score(initial, after)
    assert risk["gain"] == 0 and 0.0 <= risk["risk"] <= 1.0
    if shared == 1:
        want = p.marginal[0] @ (initial[0] | initial[1])
        assert risk["risk"] == pytest.approx(want)


def test_action_with_high_expected_gain_can_still_be_rejected():
    hold = dict(gain=0.0, risk=0.0, safe_neighbors=True, motion=0.0, mask=[])
    high = dict(gain=1.8, risk=0.12, safe_neighbors=True, motion=3.0, mask=[0, 1])
    safe = dict(gain=0.5, risk=0.03, safe_neighbors=True, motion=2.0, mask=[0])
    assert choose([hold, high, safe], "risk", 0.1) is safe
    assert choose([hold, high, safe], "risk", 0.02) is hold


def test_detecting_error_and_preserving_intent_are_separate():
    e = (("a", 0), ("b", 0))
    g = (("c", 0), ("d", 0))
    program = {e: [["seam_equal", *map(list, e)]], g: [["gather", *map(list, g), 1.4]]}
    guesses = {e: (["gather", *map(list, e), 1.3], True), g: (program[g][0], False)}
    row = grade(program, {e, g}, {g}, guesses)
    assert row["exact_damage"] and row["mixed"] and not row["mixed_ok"]
    assert row["counts"]["equal_as_gather"] == 1
