import numpy as np
import pytest

from experiments.structure.closure_motion import contrasts, fidelity, metrics, peak
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern


def rect(dx, dy):
    v = np.array([[0.0, 0.0], [90.0, 0.0], [90.0, 40.0], [0.0, 40.0]]) + np.array(
        [dx, dy]
    )
    edges = [(i, (i + 1) % 4) for i in range(4)]
    return Pattern(
        "p", {"a": Panel("a", v, edges, [Line(v[i], v[j]) for i, j in edges])}, []
    )


def test_vertex_motion_is_not_centered_fidelity():
    x, y = rect(0, 0), rect(6, 7)
    assert peak(x, y) == 13.0
    ref = metrics._geoms(x, 2.0, "centroid")[0]
    z = fidelity(y, {"a": ref}, {"a": "a"})
    assert z["iou"] == pytest.approx(1.0) and z["chamfer"] == pytest.approx(0.0)


def test_previous_barrier_and_center_are_distinct():
    late = {"ready": 0, "iou": 0.8, "chamfer": 4.0, "barrier": "endpoint", "valid": 1}
    early = {
        **late,
        "ready": 1,
        "iou": 0.75,
        "barrier": "feasible",
        "center": 12.0,
        "total": 8.0,
    }
    r = contrasts([{"a": early, "b": late}], "a", "b", {})
    assert r["endpoint"] == r["gains"] == r["iou_worse"] == r["center_over"] == 1
    assert r["total_over"] == r["feasible"] == 0 and r["iou_micro"] == -50000
