import pytest
from grade_interface_repeats import ALL, decision, difference


def test_average_within_design():
    vals = [[1, 1, 0], [0, 1, 0]]
    rows = [
        {
            "scores": {
                f"{k}_{s}": {"m": v if k == "vertical" else 1 - v}
                for k in ("vertical", "replay")
                for s, v in zip(ALL, row, strict=True)
            }
        }
        for row in vals
    ]
    assert difference(rows, "m").mean(axis=1).tolist() == pytest.approx([1 / 3, -1 / 3])


def test_need_both_repeats():
    scores = [
        {"seed": s, "support": "all", "metric": "incidence", "vertical": 2, "replay": 1}
        for s in ALL
    ]
    means = [
        {"metric": "incidence", "support": "all", "lo_ppm": 1, "group_lo": 1},
        {"metric": "exact", "support": "all", "delta_ppm": 0},
    ]
    assert decision(scores, means)["consistent"]
    scores[-1]["replay"] = 2
    assert not decision(scores, means)["consistent"]
    with pytest.raises(ValueError):
        decision(scores[:-1], means)
