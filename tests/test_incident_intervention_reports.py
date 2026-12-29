from tests.test_plan_evidence_tables import read


def test_declaration_invariants():
    base = {(v["group"], v["policy"]): v for v in read("height_intervention_scores")}
    generated = {
        (v["group"], v["policy"]): v
        for v in read("tuple_drawing_scores")
        if v["arm"] == "incident"
    }
    s = {(v["group"], v["policy"]): v for v in read("incident_intervention_scores")}
    assert len(s) == len(base) == 21
    for (g, p), r in s.items():
        if p in ("raw", "original"):
            z = generated[g, "raw" if p == "raw" else "predicted"]
            assert all(r[k] == z[k] for k in r.keys() & z.keys() - {"policy"})
        if p in ("attach", "both", "exact"):
            assert r["full_rule"] == s[g, "raw"]["complete"]
        assert r["peak_um"] <= 10000 and r["joint"] <= r["verified"] <= r["strict"]
    for g in ("all", "unseen", "novel"):
        assert s[g, "attach"]["joint"] == s[g, "original"]["verified"]
        rows = [v for v in read("incident_intervention_cases") if v["group"] == g]
        assert len(rows) == 5 and sum(v["n"] for v in rows) == s[g, "raw"]["n"]
        assert next(v for v in rows if v["category"] == "incomplete")["exact"] == 0
        for p in ("original", "attach", "role", "amount", "both", "exact"):
            assert sum(v[p] for v in rows) == s[g, p]["joint"]
        diffs = {
            v["metric"]: v
            for v in read("incident_intervention_contrasts")
            if v["group"] == g
        }
        for k in ("exact", "original"):
            d = diffs[k]
            assert (
                d["net"]
                == s[g, k]["joint"] - base[g, k]["joint"]
                == d["higher"] - d["lower"]
            )
        assert diffs["exact"]["shared_gain"] == diffs["exact"]["shared_loss"] == 0
        assert (
            diffs["change"]["net"] == diffs["exact"]["net"] - diffs["original"]["net"]
        )
        for d in diffs.values():
            assert (
                d["changed"] + d["shared"] == d["n"]
                and d["shared_net"] + d["changed_net"] == d["net"]
            )
    pairs = read("incident_intervention_pairs")
    assert len(pairs) == 27
    for v in pairs:
        if v["metric"] != "interaction":
            a, b = v["metric"].split("_")
            assert v["net"] == s[v["group"], a]["joint"] - s[v["group"], b]["joint"]
