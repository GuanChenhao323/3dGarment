from tests.test_degree_forest_tables import records


def test_reflection_decoder_anchors():
    t = {(r["group"], r["arm"]): r for r in records("reflection_decoder_scores")}
    c = {(r["group"], r["arm"]): r for r in records("reflection_decoder_changes")}
    assert len(t) == len(c) == 12
    for r in records("reflected_stitch_scores"):
        if r["arm"] == "original":
            x = t[r["group"], "height"]
            k = "order" if r["resolution"] == "sewn" else "exact"
            assert (x["graph"], x[k], x["full" if k == "order" else "exact_full"]) == (
                r["graph"],
                r["structure"],
                r["full"],
            )
    for (g, a), z in c.items():
        s = t[g, a]
        assert s["failed"] == z["failed"]
        assert (
            s["graph"]
            >= s["order"]
            >= s["kind"]
            >= s["side"]
            >= s["full"]
            >= s["exact_full"]
        )
        assert s["order"] >= s["exact"] >= s["exact_full"]
        h = c[g, "height"]
        assert z["correct"] - h["correct"] == z["new"] - z["lost"]
        assert (
            z["panels"] + z["missing"] - z["extras"]
            == h["panels"] + h["missing"] - h["extras"]
        )
        assert z["link_hits"] - h["link_hits"] == z["new_link"] - z["lost_link"]
        assert (
            z["linked"] - h["linked"]
            == z["new_link"] - z["lost_link"] + z["add_false"] - z["drop_false"]
        )
        assert z["resolved"] >= max(z["supported"], z["both_kept"])
        assert (
            sum(
                z[k]
                for k in (
                    "resolved",
                    "pending",
                    "vacant",
                    "wrong_flip",
                    "endpoint_gone",
                )
            )
            == z["conflicts"]
            == h["conflicts"]
        )
    for r in records("reflection_decoder_pairs"):
        g, a, b, k = (r[j] for j in ("group", "arm", "control", "metric"))
        p = t if k in t[g, a] else c
        gap = p[g, a][k] - p[g, b][k]
        assert round(gap * 1e6 / p[g, a]["n"]) == r["delta_ppm"]
        if p is t:
            assert r["up"] - r["down"] == gap
    for r in records("reflection_decoder_gate"):
        for k in ("order", "novel_order", "exact", "full"):
            g = "novel" if k == "novel_order" else "all"
            m = k.removeprefix("novel_")
            assert r[k] == t[g, r["arm"]][m] - t[g, r["control"]][m]
        assert r["qualifies"] == int(
            (r["order"] >= 5 or r["novel_order"] >= 2)
            and min(r["exact"], r["full"]) >= 0
        )
