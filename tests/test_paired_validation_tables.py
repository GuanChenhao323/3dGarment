"""Check development denominators and the seam accounting identity."""

from tests.test_completed_tables import rows


def test_calibration():
    tab = rows("target_replay")
    g = {r["method"]: r for r in tab}
    assert len(tab) == len(g) == 4
    raw = g["raw"]
    for r in tab:
        assert r["n"] == 500
        assert r["n_gt"] == raw["n_gt"]
        assert r["matched"] == r["checked"] == r["n_gt"]
        assert r["strict"] == r["t2"] <= r["complete"] == r["n"]
        assert r["seam_bad"] == r["gather_bad"] + r["equal_bad"] + r["ease_bad"]
        assert r["seam_bad"] == raw["seam_bad"] + r["harm"] - r["repair"]
        assert r["t2"] == raw["t2"] + r["t2_gain"] - r["t2_loss"]
        assert (
            r["gather_bad"] == raw["gather_bad"] + r["gather_harm"] - r["gather_repair"]
        )
        assert r["rejected"] == 0
        assert 0 <= r["iou_ppm"] <= 1000000 and 0 <= r["f1_ppm"] <= 1000000
    assert g["predicted"]["differs_declared"] == 0
    assert dict(g["predicted"], method="declared") == g["declared"]


def test_extra_step():
    before = next(x for x in rows("target_replay") if x["method"] == "predicted")
    [r] = rows("target_ease")
    assert r["n"] == before["n"] == 500
    for k in ("t2", "iou_ppm", "f1_ppm"):
        assert r[k] == before[k]
    assert before["t1_fail"] == r["t1"]
    assert r["bad_within_three"] <= r["bad"] == before["ease_bad"]
    assert 0 <= r["over_one"] <= r["ease"]
    assert r["t2_after"] == r["t2"] + r["gain"] - r["loss"]
    assert r["gain"] + r["loss"] <= r["changed"] <= r["n"]
    assert r["bad_after"] <= r["ease"]
    assert r["fixed"] - r["harm"] >= r["bad"] - r["bad_after"]


def test_joint_intersections():
    group = {r["method"]: r for r in rows("target_joint")}
    assert len(group) == 5
    before = group["raw"]
    [extra] = rows("target_ease")
    targets = {r["method"]: r for r in rows("target_replay")}
    targets["extra"] = {"t2": extra["t2_after"], "t1_fail": extra["t1_after"]}
    for arm, r in group.items():
        assert r["n"] == 500
        assert r["t2"] == targets[arm]["t2"]
        assert (
            r["t1_fail"]
            == targets[arm]["t1_fail"]
            == before["t1_fail"] + r["new_cut"] - r["cleared_cut"]
        )
        assert (
            max(0, r["t2"] - r["t1_fail"])
            <= r["t2_cut"]
            <= min(r["t2"], r["n"] - r["t1_fail"])
        )
        assert (
            max(0, r["t2_cut"] + r["perfect_f1"] - r["n"])
            <= r["t2_cut_f1"]
            <= min(r["perfect_f1"], r["t2_cut"])
        )
