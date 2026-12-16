from itertools import product

import pytest
from grade_edit_readback import ARMS
from summarize_edit_parents import summarize

from sewable.check.seamline import seam_line_residual


def test_signed_error_includes_motion_of_receiver():
    for t, r, s, after, remainder in product(
        (1.1, 1.6), (1.12, 1.4), (0.95, 1.05), (80.0, 100.0, 105.0), (-1.0, 0.0, 2.0)
    ):
        donor = (after + remainder) * s * r
        signed = donor / (s * t) - after
        assert signed == pytest.approx((r / t) * remainder + (r / t - 1) * after)
        assert abs(signed) == pytest.approx(
            seam_line_residual("gather", donor, after, s * t)
        )
        original = r * 100
        assert signed == pytest.approx(
            (r / t) * remainder + after / 100 * (original / t - 100)
        )
    assert seam_line_residual("gather", 120, 100, 1.2 * 1.05) > 3
    assert seam_line_residual("gather", 126, 100, 1.2 * 1.05) == pytest.approx(0)


def test_parent_breakdown_does_not_drop_unmatched_or_double_count():
    rows = []
    for i in range(134):
        methods = {
            k: {"hit": int(i % 2 == (k == "stored")), "full": 0, "failed": 0, "same": 1}
            for k in ARMS
        }
        rows.append(
            {
                "status": "stable",
                "before": int(i < 50),
                "correct": int(i % 3 == 0),
                "hold": 0,
                "floor": 0,
                "methods": methods,
            }
        )
    rows.extend([{"status": "absent"}] * 254)
    table = summarize(rows)
    assert len(table) == 20
    for k in ARMS:
        group = [r for r in table if r["method"] == k]
        assert sum(r["n"] for r in group) == 134
        assert sum(r["hit"] for r in group) == 67
        for f in ("stored_only", "other_only"):
            assert sum(r[f] for r in group) == (0 if k == "stored" else 67)
    with pytest.raises(ValueError):
        summarize(rows[:-1])
