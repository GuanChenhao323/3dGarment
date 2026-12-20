import report_free_panel_roles as report
from report_anonymous_execution import roles
from report_free_panel_roles import ALL, FIELDS, summaries


def test_role_signatures_retain_equality_and_donor():
    a = [0, ["ease", 0, 0.03], ["gather", 1, 2]]
    assert roles(a) == roles([0, ["ease", 0, 0.05], ["gather", 1, 1.8]])
    assert roles(a) != roles([0, ["ease", 1, 0.03], ["gather", 1, 2]])
    assert roles(a) != roles([0, ["ease", 0, 0.03], 0])


def test_paired_outcomes_and_units(monkeypatch):
    monkeypatch.setattr(report, "SUPPORT", {"all": 2})
    win = {**dict.fromkeys(FIELDS, 1), "iou_ppm": 930000}
    lose = {**win, "joint": 0, "full_rule": 0, "iou_ppm": 928000}
    rows = [
        {
            "group": i,
            "scores": {s: {"new": win, "before": lose if i == 0 else win} for s in ALL},
        }
        for i in range(2)
    ]
    t = summaries(rows, False, ("before", "new"), "new", ("before",), "audit")
    x = {r["metric"]: r for r in t["audit_effects.csv"]}
    assert x["joint"]["delta"] == 50
    assert x["joint"]["positive"] == len(ALL)
    assert x["joint"]["higher_images"] == 1
    assert x["iou_ppm"]["delta"] == 1000
    assert next(v for v in t["audit_changes.csv"] if v["metric"] == "joint")[
        "gain_full_rule"
    ] == len(ALL)
