from tests.test_degree_forest_tables import records


def read(key):
    return records("draft_feedback_" + key)


def test_feedback_matrix():
    old = {
        (r["group"], r["arm"], r["stage"]): r
        for r in records("conditioned_count_scores")
    }
    rows = read("scores")
    assert len(rows) == 2 * 6 * 3 * 2
    for r in rows:
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[r["group"]]
        assert (
            sum(
                r[k]
                for k in (
                    "valid",
                    "solver_failed",
                    "relation_rejected",
                    "generation_rejected",
                )
            )
            == r["n"]
        )
        assert r["peak_um"] <= (0 if r["stage"] == "raw" else 10000)
        assert r["joint"] <= min(r["verified"], r["self_pass"], r["full_rule"])
        assert r["verified"] <= r["strict"] <= r["complete"] <= r["n"]
        if r["arm"] in ("hh", "mode", "equal"):
            assert r == {"reader": r["reader"], **old[r["group"], r["arm"], r["stage"]]}
    final = {
        (r["reader"], r["group"], r["arm"]): r for r in rows if r["stage"] == "final"
    }
    assert len(final) == 36
    for r in read("pairs") + read("controls"):
        t, g, k = r.get("reader", "graph"), r["group"], r["metric"]
        a = final[t, g, r.get("arm", "ff")]
        b = (
            old[g, "aa", "final"]
            if r["control"] == "count"
            else final["proxy", g, "ff"]
            if r["control"] == "proxy"
            else final[t, g, r["control"]]
        )
        if k not in ("iou_ppm", "f1_ppm", "cd_um"):
            assert a[k] - b[k] == r["higher"] - r["lower"]
    pairs = {
        (s["reader"], s["group"], s["arm"], s["control"], s["metric"]): s
        for s in read("pairs")
    }
    assert len(pairs) == 396
    for r in read("gains"):
        t, g = r["reader"], r["group"]
        maps = [q for q in read("maps") if (q["reader"], q["group"]) == (t, g)]
        assert len(maps) == 2 and sum(s["n"] for s in maps) == final[t, g, "hh"]["n"]
        for k in ("verified", "t2", "full_rule", "joint", "self_pass"):
            z = pairs[t, g, r["arm"], r["control"], k]
            assert (
                z["higher"] == r[k + "_gain"] >= max(r[k + "_preserved"], r[k + "_cut"])
            )
            if r["control"] == "hf":
                assert sum(s[k + "_gain"] for s in maps) == r[k + "_gain"]
                assert sum(s[k + "_loss"] for s in maps) == z["lower"]
    (gate,) = read("decision")
    for r in read("gate"):
        t = r["reader"]
        assert (
            gate[t]
            == r["advance"]
            == int(
                all(r[k] for k in ("paired", "controls", "verified", "valid", "shape"))
            )
        )
        assert r["paired"] == int(pairs[t, "all", "ff", "hf", "joint"]["lo"] > 0)
        seq = [v for v in read("trace") if v["reader"] == t]

        def total(event, seq=seq):
            return sum(
                x[k]
                for x in seq
                if x["self_event"] == event
                for k in (
                    "invalid",
                    "incomplete",
                    "incorrect",
                    "unverified",
                    "own",
                    "joint",
                )
            )

        assert total("gain") + total("both") == final[t, "all", "ff"]["self_pass"]
        assert total("loss") + total("both") == final[t, "all", "hf"]["self_pass"]
        assert total("gain") + total("both") + total("loss") + total("neither") == 500
        assert (
            sum(x["new_cut"] for x in seq)
            == pairs[t, "all", "ff", "hf", "t1_fail"]["higher"]
        )
    a = final["graph", "all", "ff"]["joint"]
    assert gate["beats_proxy"] == int(a > final["proxy", "all", "ff"]["joint"])
    assert gate["beats_count"] == int(a > old["all", "aa", "final"]["joint"])
    assert gate["advance"] == gate["graph"] * gate["beats_proxy"] * gate["beats_count"]
