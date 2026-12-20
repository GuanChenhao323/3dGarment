import pytest
import report_local_shape_prior as report
from grade_local_shape_prior import movement


def test_incompatible_program_is_not_an_attainable_success():
    z = dict.fromkeys(report.GATES, 1)
    assert report.stop(z) == "ready"
    with pytest.raises(ValueError):
        report.stop({**z, "complete": 0})


def test_feasibility_changes_at_different_stages(monkeypatch):
    monkeypatch.setattr(report, "SUPPORT", {"all": 2})
    a = {**dict.fromkeys(report.METRICS, 0), **dict.fromkeys(report.GATES, 1)}
    b = {**a, "feasible": 0}
    c = {**b, "complete": 0, "full_rule": 0, "full_side": 0}
    rows = [
        {"scores": {"geometry": b, "role": x, "free": y}, "group": i, "support": {}}
        for i, (x, y) in enumerate(((a, b), (c, a)))
    ]
    t = report.summarize(rows)
    z = t["shapeprior_stages.csv"][1]
    assert z["gain_feasible"] == z["loss_complete"] == 1
    assert (
        next(
            q
            for q in t["shapeprior_effects.csv"]
            if q["baseline"] == "free"
            and q["arm"] == "role"
            and q["metric"] == "feasible"
        )["delta"]
        == 0
    )


def test_movement_uses_per_vertex_l1():
    a = {"stitches": [], "panels": [{"verts": [[0, 0], [2, 1], [2, 2]]}]}
    b = {"stitches": [], "panels": [{"verts": [[3, 3], [2, 1], [2, 2]]}]}
    assert movement(a, b) == (6000, 2000)
    with pytest.raises(ValueError):
        movement(a, {**b, "stitches": [1]})
