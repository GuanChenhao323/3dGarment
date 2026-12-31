from tests.test_degree_forest_tables import records


def test_anonymous_recovery():
    totals = records("endpoint_anonymous")
    t = {(x["group"], x["arm"]): x for x in totals}
    assert len(t) == len(totals) == 12
    for tab in ("endpoint_supervision", "observed_graph_scores"):
        for r in records(tab):
            key = r["group"], r["arm"]
            if key in t:
                v = t[key]
                for k in r.keys() & v.keys():
                    assert r[k] == v[k], (tab, key, k)
                if tab == "observed_graph_scores":
                    assert r["lookup"] == v["lookup_full"]
                    assert r["lookup_exact"] == v["lookup_exact_full"]
    for v in totals:
        assert v["oriented"] >= v["counts"] >= v["kind"] >= v["donor"] >= v["full"]
        assert v["exact"] >= v["exact_kind"] >= v["exact_donor"] >= v["exact_full"]
        for m in ("kind", "donor", "full"):
            assert v[m] >= v["exact_" + m]
        for prefix in ("", "exact_"):
            assert (
                v[prefix + "donor"]
                >= v["both_" + prefix + "roles"]
                >= v["both_" + prefix + "full"]
            )
            assert v["lookup_" + prefix + "donor"] >= v["lookup_" + prefix + "full"]
            for named, anon, overlap in (
                ("roles", "donor", "roles"),
                ("named", "full", "full"),
            ):
                a, b = v[named], v[prefix + anon]
                assert (
                    min(a, b) >= v["both_" + prefix + overlap] >= max(0, a + b - v["n"])
                )

    pairs = records("endpoint_anonymous_pairs")
    cells = records("endpoint_anonymous_overlap")
    assert len(pairs) == 192 and len(cells) == 144
    for p in pairs:
        g, a, b, m = p["group"], p["arm"], p["control"], p["metric"]
        v = t[g, a]
        other = v["lookup_" + m] if b == "lookup" else t[g, b][m]
        assert p["higher"] - p["lower"] == v[m] - other
        assert p["higher"] + p["lower"] <= v["n"]
        assert p["delta"] == round(1e6 * (v[m] - other) / v["n"])
        if b == "lookup" or m not in ("donor", "exact_donor"):
            continue
        q = [
            z
            for z in cells
            if all(z[k] == p[k] for k in ("group", "arm", "control", "metric"))
        ]
        assert len(q) == 4 and sum(r["n"] for r in q) == v["n"]
        assert sum(r["gain"] for r in q) == p["higher"]
        assert sum(r["loss"] for r in q) == p["lower"]
        shape = "oriented" if m == "donor" else "exact"
        for k, name in (("arm_structure", a), ("control_structure", b)):
            assert sum(r["n"] for r in q if r[k]) == t[g, name][shape]
        for r in q:
            assert r["gain"] + r["loss"] + r["both"] + r["neither"] == r["n"]
            assert not r["gain"] or r["arm_structure"]
            assert not r["loss"] or r["control_structure"]
            assert not r["both"] or (r["arm_structure"] and r["control_structure"])
