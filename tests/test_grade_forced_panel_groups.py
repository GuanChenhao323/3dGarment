from experiments.structure.grade_forced_panel_groups import METRICS, prefix, status


def test_no_cross_plan_joint_success():
    z = dict.fromkeys(METRICS, 0)
    row = {
        "height": {**z, "valid": 1, "exact": 1},
        "choices": [{**z, "valid": 1, "named": 1}, z],
    }
    assert not prefix(row, 0)["named"]
    a = prefix(row, 2)
    assert a["exact"] and a["named"] and not a["exact_named"]


def test_outcome_partition():
    z = {
        "valid": 0,
        "panels": 0,
        "stitches": 0,
        "panel_delta": -2,
        "stitch_delta": 3,
        "incidence": 0,
        "oriented": 0,
    }
    assert status(z) == "failed"
    for key, want in (
        ("valid", "panel_under"),
        ("panels", "stitch_over"),
        ("stitches", "connection"),
        ("incidence", "order"),
        ("oriented", "signed"),
    ):
        z[key] = 1
        assert status(z) == want
