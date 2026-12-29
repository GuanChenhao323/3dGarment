"""Reconcile selected scores against identical-command candidates and independent Free."""

from tests.test_corner_reports import data


def test_cut_check():
    orig = {(r["group"], r["arm"], r["stage"]): r for r in data("corner_scores")}
    new = {(r["group"], r["arm"]): r for r in data("corner_cut_scores")}
    assert len(new) == 24
    for (g, a), r in new.items():
        free = "free_" + a.split("_")[-1]
        if a == free:
            assert r == {**orig[g, a, "final"], "fallback": 0}
            continue
        assert r["fallback"] == orig[g, a, "raw"]["t1_fail"]
        assert r["t1_fail"] <= orig[g, free, "final"]["t1_fail"]
        assert r["joint"] == orig[g, a, "final"]["joint"]
        assert r["peak_um"] <= 10000
    effects = data("corner_cut_pairs")
    assert len(effects) == 528
    for row in effects:
        g, a, b, k = [row[j] for j in ("group", "arm", "control", "metric")]
        left = new[g, a]
        right = (
            orig[g, b.removeprefix("base_"), "final"]
            if b.startswith("base_")
            else new[g, b]
        )
        if k in ("iou_ppm", "f1_ppm", "cd_um"):
            diff = left[k + "_sum"] - right[k + "_sum"]
        else:
            assert row["positive"] - row["negative"] == left[k] - right[k]
            diff = 1000000 * (left[k] - right[k])
        assert abs(diff - row["delta"] * row["n"]) <= row["n"] / 2
        if b.startswith("base_") and k == "joint":
            assert row["positive"] == row["negative"] == 0
        if a == "coupled_image" and b == "free_image" and k == "t1_fail":
            assert row["positive"] == 0
    for r in data("corner_shift_tail"):
        v = orig[r["group"], r["arm"], "raw"]
        assert r["max_um"] == v["max_initial_shift_um"] >= r["p90_um"] >= r["p50_um"]
        assert r["cut_above100"] <= r["above100"] <= r["n"]
    for v in data("corner_cut_gate"):
        assert v["advance"] == 0
        assert v["pass"] == int(v["control"] in ("free_image", "signal_image"))
    z = new["all", "coupled_image"]
    assert (z["joint"], z["verified"], z["t1_fail"], z["t2"]) == (96, 103, 60, 158)
