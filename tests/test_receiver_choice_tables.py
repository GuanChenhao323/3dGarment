from tests.test_degree_forest_tables import records


def test_fixed_label_ceilings_and_controls():
    scores = {(v["group"], v["arm"]): v for v in records("receiver_choice_scores")}
    assert len(scores) == 15
    caps = {r["group"]: r for r in records("receiver_cover_scores")}
    for g in records("receiver_choice_support"):
        k = g["group"]
        assert g["shared"] + g["fallback"] == g["variable"] <= g["n"]
        assert g["gain"] + g["tie"] == g["shared"]
        assert g["gain"] <= g["multi_shared"] <= g["multiple"]
        assert g["full32"] <= g["shared"]
        assert g["exact"] <= g["signed"] <= g["signed_donor"]
        assert g["exact"] <= min(g["exact_donor"], caps[k]["minimax"])
        for arm in ("median", "global", "separate", "joint", "shift"):
            s = scores[k, arm]
            assert s["changed"] <= g["variable"] and s["n"] == g["n"]
            assert s["exact"] <= s["signed"] <= g["signed"]
            assert s["exact"] <= g["exact"]
    for r in records("receiver_choice_pairs"):
        g, m = r["group"], r["metric"]
        assert (
            scores[g, "joint"][m] - scores[g, r["control"]][m] == r["gain"] - r["loss"]
        )
    for r in records("receiver_choice_intervals"):
        assert r["groups"] == 325 and r["delta_ppm"] == 2000 * (r["gain"] - r["loss"])
    a = scores["all", "joint"]
    b = scores["all", "median"]
    assert (b["signed"], b["exact"], b["named"]) == (119, 78, 77)
    promote = (
        a["signed"] >= 124
        and a["signed"]
        > max(scores["all", k]["signed"] for k in ("separate", "shift", "global"))
        and a["exact"] >= 78
    )
    assert records("receiver_choice_gate") == [{"draw": int(promote)}]
