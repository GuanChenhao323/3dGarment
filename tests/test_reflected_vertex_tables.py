from tests.test_degree_forest_tables import records


def test_s298_parent_and_reflection_choices():
    t = {(r["group"], r["arm"]): r for r in records("reflected_scores")}
    assert len(t) == 9
    for r in records("panel_swap_screen"):
        if r["arm"] == "coupled":
            assert t[r["group"], "coupled"] == r
    x = {(r["group"], r["arm"], r["map"]): r for r in records("reflected_links")}
    assert len(x) == 12
    for (g, a, m), s in x.items():
        assert 0 <= s["peak_um"] <= 10000
        assert (
            s["hit"] + s["extra"]
            == s["called"]
            == x[g, "learned", "geometry"]["called"]
        )
        assert s["targets"] == s["hit"] + s["miss"] == x[g, "near", "named"]["targets"]
        assert 0 <= s["unmapped"] <= s["extra"]
        assert s["changed"] <= s["n"] and s["capped"] <= s["called"]
        assert s["any_hit"] <= s["hit"] and s["any_extra"] <= s["extra"]
    b = records("reflected_pairs")
    assert len(b) == 72
    for r in b:
        g, a, c, k = (r[j] for j in ("group", "arm", "control", "metric"))
        diff = t[g, a][k] - t[g, c][k]
        if k.endswith("_ppm"):
            assert abs(diff - r["delta"]) <= 1
        elif k in ("matched", "over"):
            assert abs(diff * 1000000 - r["delta"] * t[g, a]["n"]) <= t[g, a]["n"]
        else:
            assert r["higher"] - r["lower"] == diff
    changes = records("reflected_changes")
    assert len(changes) == 12
    for (g, a), s in t.items():
        if a == "coupled":
            continue
        subset = [r for r in changes if (r["group"], r["arm"]) == (g, a)]
        assert sum(r["n"] for r in subset) == s["n"]
        for k in ("complete", "full_rule", "t1_fail"):
            assert (
                sum(r[k + "_up"] - r[k + "_down"] for r in subset)
                == s[k] - t[g, "coupled"][k]
            )
    for z in records("reflected_gate"):
        a = z["arm"]
        assert z["novel_gain"] == int(
            t["novel", a]["complete"] >= t["novel", "coupled"]["complete"] + 2
        )
        assert z["gain"] == int(
            t["all", a]["complete"] >= t["all", "coupled"]["complete"] + 5
        )
        assert z["cuts"] == int(
            t["all", a]["t1_fail"] <= t["all", "coupled"]["t1_fail"]
        )
        assert z["fidelity"] == int(
            all(
                t["all", a][k] >= t["all", "coupled"][k] - 1000000
                for k in ("f1_ppm_sum", "iou_ppm_sum")
            )
        )
        assert z["project"] == int(
            (z["gain"] or z["novel_gain"]) and z["cuts"] and z["fidelity"]
        )
