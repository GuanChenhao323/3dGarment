from tests.test_plan_evidence_tables import read


def test_drawing_archive_and_paired_reconciliation():
    s = {(r["group"], r["arm"], r["policy"]): r for r in read("tuple_drawing_scores")}
    assert len(s) == 48
    old = [r for r in read("height_drawing_scores") if r["arm"] == "height"]
    assert len(old) == 12
    for r in old:
        assert s[r["group"], "height", r["policy"]] == r
    for (g, k, p), r in s.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert (
            r["valid"]
            + r["generation_rejected"]
            + r["relation_rejected"]
            + r["solver_failed"]
            == r["n"]
        )
        assert r["peak_um"] <= (0 if p == "raw" else 10000)
        assert r["joint"] <= r["verified"] <= r["strict"] <= r["t2"]
        assert r["joint"] <= r["full_rule"] <= r["complete"]
        assert r["over"] + r["fixed"] - r["harmed"] == s[g, k, "raw"]["over"]
        assert r["iou_ppm"] == round(r["iou_sum"] / r["n"])
        assert r["f1_ppm"] == round(r["f1_sum"] / r["n"])
    pairs = read("tuple_drawing_pairs")
    assert len(pairs) == 474
    for v in pairs:
        g, a, b, k = v["group"], v["arm"], v["control"], v["metric"]
        x = s[g, a, "predicted"]
        y = s[g, a, b] if b in ("mode", "raw", "equal") else s[g, b, "predicted"]
        if k.endswith("_ppm"):
            field = k.replace("_ppm", "_sum")
            assert abs(v["delta"] - (x[field] - y[field]) / x["n"]) <= 0.501
        else:
            assert v["higher"] - v["lower"] == x[k] - y[k]
            assert v["delta"] == round(1e6 * (x[k] - y[k]) / x["n"])
        assert v["lo"] <= v["hi"] and v["higher"] + v["lower"] <= x["n"]
    steps = read("tuple_drawing_steps")
    assert len(steps) == 15
    for z in steps:
        a, b = [s[z["group"], z[k], "predicted"] for k in ("arm", "control")]
        assert z["raw"] + z["execution"] == z["final"] == a["t2"] - b["t2"]
        assert (
            z["same_gained"]
            + z["different_gained"]
            - z["same_lost"]
            - z["different_lost"]
            == a["joint"] - b["joint"]
        )
        assert z["different_gained"] + z["different_lost"] <= z["changed"]
        assert z["same_gained"] + z["same_lost"] <= z["n"] - z["changed"]
    (gate,) = read("tuple_drawing_gate")
    assert gate["downstream"] == all(v for k, v in gate.items() if k != "downstream")
