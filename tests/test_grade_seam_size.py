import pytest

from experiments.structure import grade_seam_size as grade


def test_goals():
    v = [[3.0, 4.0]]
    z = {
        "original": [[4.0, 4.0]],
        "raw": [[5 / 2**0.5] * 2],
        "pair": [[3.0, 3.0]],
        "side": None,
    }
    grade.check(z, v)
    for bad in (
        {"pair": [[12.0, 12.0]]},
        {"side": [[2.0, 3.0]]},
        {"raw": [[5.0, 5.0]]},
    ):
        with pytest.raises(ValueError):
            grade.check({**z, **bad}, v)


def test_gate():
    sums = {
        k: {"combined": 60, "located": 84, "cut_ok": 274, "goal": 3.0}
        for k in grade.ARMS
    }
    sums["pair"].update(combined=61, located=85, goal=2.9)
    sums["side"]["combined"] = 61
    assert grade.decision(sums)["advance"] == 1
    for k, v in (("cut_ok", 273), ("goal", 3.0), ("combined", 60), ("located", 84)):
        assert grade.decision({**sums, "pair": {**sums["pair"], k: v}})["advance"] == 0


def test_rejected_cost_and_flow():
    b = {
        "valid": 1,
        "goal": 2.0,
        "drawn": 4.0,
        "rms": 20.0,
        "located": 1,
        "cut_ok": 1,
        "length_ok": 0,
    }
    a = {**b, "goal": 1.0, "drawn": 3.0, "rms": 18.0}
    rows = [
        {"eligible": 1, "scores": {"pair": s, "original": b}, "instructions": 0}
        for s in (a, b, {"valid": 0, "goal": None})
    ]
    assert grade.median(rows, "pair", "goal") == 2.0
    assert grade.median(rows[1:], "pair", "goal") == float("inf")
    assert list(grade.transitions(rows).values()) == [1, 1, 1, 1, 1, 0, 0]
