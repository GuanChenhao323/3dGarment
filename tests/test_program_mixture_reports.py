from tests.test_plan_evidence_tables import read


def test_match_old_programs_and_recompute_all_gates():
    old = {
        (v["group"], v["arm"]): v for v in read("tuple_signed") if v["arm"] != "union"
    }
    scores = {(v["group"], v["arm"], v["reader"]): v for v in read("mixture_scores")}
    assert len(scores) == 84 and len(old) == 12
    for (g, a), orig in old.items():
        z = scores[g, a, "original"]
        for field in (
            "n",
            "signed",
            "seams",
            "kind",
            "role",
            "full",
            "edits_kind",
            "edits_role",
            "edits_full",
        ):
            assert z[field] == orig[field]
        assert scores[g, a, "lookup"]["full"] == orig["lookup"]
        for k in ("kind", "role", "full"):
            assert (
                scores[g, a, "switch"][k]
                >= scores[g, a, "whole"][k]
                >= max(scores[g, a, "shared"][k], scores[g, a, "marginal"][k])
            )
    for z in scores.values():
        assert z["full"] <= z["role"] <= z["kind"] <= z["signed"] <= z["n"]
        assert z["edits_kind"] <= z["edits_role"] <= z["edits_full"] <= z["seams"]
    for z in read("mixture_choices"):
        assert z["n"] == sum(z["select_" + str(i)] for i in range(5))
        assert z["different"] == z["n"] - z["select_0"]
        assert z["n"] + z["different"] <= z["unique"] <= 5 * z["n"]
    pairs = read("mixture_pairs")
    assert len(pairs) == 144
    for t in pairs:
        q = scores[t["group"], t["arm"], "shared"]
        b = scores[t["group"], t["arm"], t["control"]]
        assert q[t["metric"]] - b[t["metric"]] == t["higher"] - t["lower"]
        assert t["delta"] == round((t["higher"] - t["lower"]) * 1000000 / q["n"])
        assert t["lo"] <= t["delta"] <= t["hi"]
    a = scores["all", "height", "shared"]
    b = scores["all", "height", "original"]
    c = scores["all", "height", "independent"]
    (gate,) = read("mixture_gate")
    assert gate["full"] == int(
        a["full"] >= 5 + max(b["full"], c["full"]) and a["role"] >= b["role"]
    )
    for r in pairs:
        if (r["group"], r["control"], r["metric"]) == ("novel", "original", "full"):
            assert gate[r["arm"]] == int(r["higher"] > 0 and r["higher"] >= r["lower"])
