import pytest
from curve_decision import decisions


def samples(bounded=False):
    sizes = {"free": 10, "shape": 11, "graph": 12}
    if bounded:
        sizes.update(bounded_shape=12, bounded_graph=13)
    return [
        {
            k: {
                "verified": int(i < n),
                "complete": int(i < n + 2),
                "joint": int(i < 5),
                "t1_fail": 0,
                "iou_ppm": 300000,
                "f1_ppm": 400000,
            }
            for k, n in sizes.items()
        }
        for i in range(500)
    ]


@pytest.mark.parametrize(
    "metric,change", [("iou_ppm", -1), ("f1_ppm", -1), ("joint", -1), ("t1_fail", 1)]
)
def test_guardrails(metric, change):
    rows = samples()
    assert decisions(rows, False)["advance_graph"]
    rows[0]["graph"][metric] += change
    result = decisions(rows, False)
    assert not result["advance_graph"]
    assert result["original"][0]["failed"] == [metric]


def test_center_and_incidence_are_separate():
    rows = samples(True)
    rows[14]["bounded_shape"]["complete"] = 1
    result = decisions(rows, True)
    assert result["advance_graph"] and result["center_eligible"]
    assert not result["assignment_beats_shape"]
    assert result["guarded"][1]["failed"] == ["complete"]
    rows[12]["bounded_graph"]["verified"] = 0
    assert not decisions(rows, True)["center_eligible"]


def test_incomplete_comparison():
    with pytest.raises(ValueError):
        decisions(samples()[:-1], False)
    with pytest.raises(ValueError):
        decisions(samples(), True)
