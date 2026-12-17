import pytest
from summarize_bundle_execution import CONTROLS, gate


def test_lower_bounds_and_exact_mean_tolerance():
    rows = [
        {"control": k, "metric": "joint", "lo_ppm": 1, "group_lo": 1} for k in CONTROLS
    ]
    base = {"iou_sum": 300000000, "f1_sum": 310000000, "verified": 80, "t1_fail": 72}
    v = {**base, "iou_sum": 299000000}
    assert gate(v, base, rows)["adopt"]
    assert not gate({**v, "iou_sum": 298999999}, base, rows)["adopt"]
    rows[-1]["group_lo"] = 0
    assert not gate(v, base, rows)["adopt"]
    with pytest.raises(ValueError):
        gate(v, base, rows[:-1])
