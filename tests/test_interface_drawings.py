import pytest
from grade_interface_drawings import CONTROLS, METHODS, STAGES, changes, gate, stage


def decision(d=-5000, ci=1, j=5):
    scores = [
        {
            "support": "all",
            "method": k,
            "verified": 10 + (k == "vertical"),
            "joint": j if k == "vertical" else 5,
        }
        for k in METHODS
    ]
    scores.append({"support": "novel", "method": "vertical", "incidence_verified": 0})
    pairs = [{"metric": "verified", "control": "replay", "lo_ppm": 1, "group_lo": ci}]
    pairs.extend(
        {"metric": m, "control": k, "delta_ppm": d}
        for k in CONTROLS
        for m in ("iou_ppm", "f1_ppm")
    )
    return gate(scores, pairs)


def test_gate_separates_novel_coverage_and_mean_gain():
    assert decision()["advance"] and decision()["novel"] == 0
    assert not decision(-5001)["advance"]
    assert not decision(ci=0)["advance"]
    assert not decision(j=4)["advance"]


def mock(n):
    return {
        m: int(n > i)
        for i, m in enumerate(("valid", "complete", "t2", "verified", "joint"))
    }


@pytest.mark.parametrize("n", range(6))
def test_first_failure(n):
    assert stage(mock(n)) == STAGES[n]


def test_conditional_changes():
    rows = [
        {
            "graph": {k: int(k == "vertical") for k in METHODS},
            "scores": {k: mock(1 if k == "vertical" else 4) for k in METHODS},
        }
    ]
    result = changes(rows)
    assert sum(r["n"] for r in result) == 4
    for r in result:
        assert (
            r["vertical_incomplete"]
            == r["control_verified"]
            == int(r["graph"] == "gain")
        )
