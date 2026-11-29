import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip(
    "assets.bodies.body_params", reason="Requires the GarmentCode environment"
)
from localize_sleeve_damage import METHODS, evaluate, predict_damage, thresholds
from repair_localized_sleeves import selections, summary


def test_abstention_counts_as_a_miss_on_a_damaged_design():
    rows = [
        {
            "eligible": [True, True, False, True],
            "broken": [False, True, True, False],
            "scores": {},
        }
    ]
    result = evaluate(rows, dict.fromkeys(METHODS, 0.5))["mixture"]
    assert (result["eligible"], result["fn"], result["tn"]) == (3, 1, 2)
    assert result["abstained"] == 1 and result["exact_damaged"] == 0


def test_tied_calibration_and_withheld_target_mask():
    rows = [
        {
            "eligible": [True] * 4,
            "broken": [False] * 4,
            "scores": {n: [1.0] * 4 for n in METHODS},
        }
        for _ in range(5)
    ]
    cut = thresholds(rows)
    mask = selections(rows[0]["scores"], cut, [True, False, False, False])
    assert mask["known_damage"] == (0,)
    assert all(mask[name] == () for name in METHODS)
    grid = np.linspace(np.log(1.1), np.log(2.5), 512)
    fit = {
        "grid": grid,
        "prior": np.full(len(grid), 1 / len(grid)),
        "p_shared": 0.95,
        "noise": [{"center": 0, "scales": [0.005, 0.08], "weights": [0.9, 0.1]}],
    }
    scores = predict_damage(
        [(180, 100), (140, 100), (140, 100), (140, 100)], [1.4] * 4, fit
    )
    assert scores["withheld_mixture"][0] > 0.95
    assert scores["withheld_mixture"][2] < 0.2


def test_closed_loop_preservation_checks_both_damage_and_clean_twin():
    from repair_localized_sleeves import ARMS

    clean = {
        "id": "g",
        "view": "clean",
        "broken": 0,
        "arms": {
            n: {"lost": 0, "untouched_over_1mm": int(n == "original"), "recovered": []}
            for n in ARMS
        },
    }
    damaged = {
        "id": "g",
        "view": "broad",
        "broken": 2,
        "arms": {
            n: {"lost": 0, "untouched_over_1mm": 0, "recovered": [0, 1]} for n in ARMS
        },
    }
    result = summary([clean, damaged])["broad"]
    assert (
        result["original"]["recovered"] == 2 and result["original"]["strict_all"] == 0
    )
    assert result["mixture"]["strict_all"] == 1


def test_repair_risk_selection_defaults_to_no_action_and_rejects_harm():
    from calibrate_sleeve_repair_harm import select_policy

    def record(harm, repaired):
        return {
            "designs": 175,
            "harm": harm,
            "views": {
                view: dict(strict_all=repaired, strict_any=repaired, recovered=repaired)
                for view in ("sparse", "broad")
            },
        }

    grid = {
        "aggressive": ("mixture", 0.5),
        "strict": ("mixture", 0.99),
        "rule": ("original", 3),
    }
    results = select_policy(
        {"aggressive": record(30, 40), "strict": record(0, 6), "rule": record(25, 9)},
        grid,
    )
    assert results["selected"]["0.1"] == {"mixture": "strict", "original": "untreated"}
    assert results["upper_bounds"]["strict"] < 0.05
