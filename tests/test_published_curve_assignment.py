from tests.test_plan_evidence_tables import SIZES, crosscheck, read


def test_archive_and_stages():
    g = crosscheck("curve_assignment")
    assert len(g) == 15
    for ref in read("verified_outlines_scores"):
        if ref["method"] == "free":
            assert g[ref["support"], "free"] == ref
    transitions = read("curve_assignment_transitions")
    for r in read("curve_assignment_initial"):
        tag, m = r["support"], r["method"]
        z = g[tag, m]
        assert r["n"] == SIZES[tag]
        assert r["over"] - z["fixed"] + z["harmed"] == z["over"]
        rows = [x for x in transitions if x["support"] == tag and x["method"] == m]
        assert sum(x["initial"] for x in rows) == r["complete"]
        for f in ("n", "complete", "verified", "joint"):
            assert sum(x[f] for x in rows) == z[f]
    for tag, n in SIZES.items():
        for a, b in (("graph", "shape"), ("graph", "free"), ("shape", "free")):
            rows = {
                r["metric"]: r
                for r in read("curve_assignment_overlap")
                if (r["support"], r["method"], r["control"]) == (tag, a, b)
            }
            assert sum(r["n"] for r in rows.values()) == n
            for m, t in ((a, "gain"), (b, "loss")):
                assert rows[t]["n"] + rows["both"]["n"] == g[tag, m]["complete"]
                for f in ("verified", "joint"):
                    assert (
                        sum(r[f + "_" + t] + r[f + "_both"] for r in rows.values())
                        == g[tag, m][f]
                    )
