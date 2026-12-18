import pytest
from grade_paired_contour_prior import ARMS, gate


def example():
    scores = [
        {
            "support": "all",
            "method": k,
            "complete": 6 + (k == "paired"),
            "verified": 2 + (k == "paired"),
            "joint": 2,
            "t1_fail": 0,
        }
        for k in ARMS
    ]
    scores.append({"support": "novel", "method": "paired", "verified": 0})
    pairs = [
        {
            "method": "paired",
            "control": "original",
            "metric": "verified",
            "lo_ppm": 1,
            "group_lo": 2,
        }
    ]
    pairs.extend(
        {"method": "paired", "control": k, "metric": m, "delta_ppm": -5000}
        for k in ARMS[:-1]
        for m in ("iou_ppm", "f1_ppm")
    )
    return scores, pairs


@pytest.mark.parametrize(
    "m,d", [("joint", 1), ("t1_fail", -1), ("complete", 1), ("verified", 1)]
)
def test_both_controls(m, d):
    scores, pairs = example()
    assert gate(scores, pairs)["advance"] and gate(scores, pairs)["novel"] == 0
    if m == "t1_fail":
        scores[2][m] = 1
    else:
        scores[1][m] += d
    assert not gate(scores, pairs)["advance"]


def test_need_paired_uncertainty_and_fidelity():
    scores, pairs = example()
    pairs[0]["group_lo"] = 0
    assert not gate(scores, pairs)["advance"]
    pairs[0]["group_lo"] = 1
    pairs[-1]["delta_ppm"] -= 1
    assert not gate(scores, pairs)["advance"]
