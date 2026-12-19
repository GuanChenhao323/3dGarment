from grade_spatial_panels import METHODS, METRICS, change, tables


def test_loss_and_design_counts():
    assert change([-3, 0, 2, 4]) == {"gain": 6, "loss": 3, "better": 2, "worse": 1}


def test_direction_and_no_exclusion():
    rows = []
    for k in (1, 0):
        r = {"novel": False, "unseen": False}
        for group, fields in METRICS.items():
            r[group] = {arm: dict.fromkeys(fields, 0) for arm in METHODS}
        r["roster"]["coarse"]["missing"] = k * 3
        r["roster"]["fine"]["missing"] = 1 - k
        r["scores"]["coarse"]["incidence"] = k
        rows.append(r)
    result = tables(rows)
    changes = {
        r["metric"]: r
        for r in result["spatial_effects.csv"]
        if r["method"] == "fine" and r["control"] == "coarse"
    }
    z = changes["missing"]
    assert z["n"] == 2 and z["gain"] == 3 and z["loss"] == 1
    assert z["better"] == z["worse"] == 1
    assert changes["incidence"]["gain"] == 0
    assert changes["incidence"]["loss"] == 1
    assert len(result["spatial_scores.csv"]) == 4
