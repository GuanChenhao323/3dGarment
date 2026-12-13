import pytest
from audit_action_addresses import difference, summary


def test_same_number_different_seams():
    v = difference({0, 1}, {0, 2}, 3)
    assert v["shared"] == v["introduced"] == v["removed"] == 1
    with pytest.raises(ValueError):
        difference({3}, set(), 3)


def test_rejected_stays_in_denominator():
    v = {
        "valid": 1,
        "fixed_panel_f1": 900000,
        "rematched_f1": 800000,
        "address": 1,
        "chord": 0,
        "direction": 0,
        "closure": 0,
    }
    rows = [
        {"novel": 0, "population": "ordinary", "stats": s} for s in (v, {"valid": 0})
    ]
    (a,) = summary(rows)
    assert a["cases"] == 2 and a["valid"] == 1 and a["fixed_panel_f1"] == 450000
    v["closure"] = 1
    with pytest.raises(ValueError):
        summary(rows)
