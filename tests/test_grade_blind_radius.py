import math

import pytest

from experiments.structure import grade_blind_radius as study
from experiments.structure import radius_score as score


def test_no_hidden_motion_allowance(monkeypatch):
    monkeypatch.setattr(score.neutral, "displacement", lambda p, q: 12)
    with pytest.raises(ValueError):
        score.check_motion(None, None, 10)
    assert score.check_motion(None, None, 12) == 12
    for v in [math.nan, math.inf, -1]:
        with pytest.raises(ValueError):
            score.check_motion(None, None, v)


def test_failed_solves_are_counted():
    z = score.failed({"status": "solver_failed"})
    assert (
        z["solver_failed"] == 1
        and z["signed_verified"] == z["valid"] == z["signed_joint"] == 0
    )
    with pytest.raises(ValueError):
        score.failed({"status": "ok"})


def test_paired_resampling_retains_ties():
    a = dict.fromkeys(study.METRICS, 0)
    b = {**a, "f1_ppm": 1000, "signed_verified": 1}
    records = [{"a": a, "b": b}, {"a": b, "b": a}, {"a": b, "b": b}]
    totals = {r["metric"]: r for r in study.contrast(records, "a", "b", {})}
    for m in ("signed_verified", "f1_ppm"):
        row = totals[m]
        assert row["diff_ppm"] == 0 and row["higher"] == row["lower"] == 1
        assert row["lo"] < 0 < row["hi"]
    assert totals["f1_ppm"]["hi"] <= 1000
