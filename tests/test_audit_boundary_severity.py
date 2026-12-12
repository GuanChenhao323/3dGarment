from audit_boundary_severity import severity


def test_worst_new_excess_per_unique_address():
    v = {
        "analytic": [3.0, 3.1, 1.0],
        "metric": [3.002, 10.0, 0.0],
        "mesh10": [3.006, 10.0, 3.2],
        "mesh25": [3.0, 10.0, 3.55],
    }
    row = severity([{"errors": {"m": v}}], "m", "joint")
    assert row["designs"] == 1 and row["crossings"] == 2
    assert row["above_10"] == row["above_500"] == 1
    assert row["max_um"] == 550
