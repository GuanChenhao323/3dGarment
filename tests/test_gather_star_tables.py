from tests.test_degree_forest_tables import records


def test_star_results():
    scores = {(r["group"], r["arm"]): r for r in records("gather_star_scores")}
    sizes = {r["group"]: r for r in records("gather_star_sizes")}
    assert len(scores) == 24 and len(sizes) == 6
    for g, r in sizes.items():
        assert r["linked"] <= r["n"]
        assert r["stars"] <= r["pairs"] <= r["nvar"]
        assert max(r["disjoint"], r["nonidentity"]) <= r["pairs"] - r["stars"]
        for k in ("learned", "median", "shift", "equal"):
            t = scores[g, k]
            assert t["exact"] <= t["signed"] <= r["n"] == t["n"]
            if k != "shift":
                assert t["changed"] <= r["linked"]
    for r in records("draft_role_amounts_scores"):
        if r["arm"] == "median" and r["group"] in ("all", "unseen", "novel", "gain"):
            s = scores["included" if r["group"] == "gain" else r["group"], "median"]
            for m in ("signed", "exact", "geometric"):
                if m == "geometric" or r["group"] != "gain":
                    assert r[m] == s[m]
    for r in records("gather_star_pairs"):
        a = scores["all", "learned"]
        b = scores["all", r["control"]]
        diff = a[r["metric"]] - b[r["metric"]]
        assert diff == r["gain"] - r["loss"] and 2000 * diff == r["delta_ppm"]
        assert r["groups"] == 325


def test_star_diagnostics():
    aids = records("gather_star_assisted")
    relative = {
        r["group"]: r for r in records("gather_relative_scores") if r["scope"] == "pair"
    }
    for r in aids:
        q = relative["gains" if r["group"] == "included" else r["group"]]
        assert r["n"] == q["n"] and r["bound_independent"] == q["absolute"]
        assert r["fixed"] + r["harmed"] <= r["children"]
        assert (
            max(r["bound_equal"], r["bound_learned"], r["ok"]) <= r["bound_independent"]
        )
        if r["arm"] in ("equal", "learned"):
            assert r["ok"] <= r["bound_" + r["arm"]]
    direct = {r["arm"]: r for r in aids if r["group"] == "directed"}
    assert (
        len({(r["supplied"], r["invalid"], r["children"]) for r in direct.values()})
        == 1
    )
    (gate,) = records("gather_star_gate")
    assert gate["controls"] == int(
        direct["learned"]["ok"]
        > max(direct[k]["ok"] for k in ("equal", "unchanged", "proportion"))
    )
    assert gate["edit"] == int(
        all(gate[k] for k in ("controls", "children", "compact", "support"))
    )
