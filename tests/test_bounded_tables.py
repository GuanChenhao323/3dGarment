from tests.test_plan_evidence_tables import SIZES, crosscheck, read


def test_unchanged_archived_scores_and_transitions():
    g = crosscheck("bounded_centers")
    assert len(g) == 25
    for ref in read("curve_assignment_scores"):
        assert ref == g[ref["support"], ref["method"]]
    transitions = read("bounded_centers_transitions")
    for r in read("bounded_centers_initial"):
        key = r["support"], r["method"]
        score = g[key]
        assert r["over"] - score["fixed"] + score["harmed"] == score["over"]
        t = [v for v in transitions if (v["support"], v["method"]) == key]
        assert len(t) == 6 and sum(v["initial"] for v in t) == r["complete"]
        for k in ("complete", "verified", "joint", "n"):
            assert sum(v[k] for v in t) == score[k]
    for tag, n in SIZES.items():
        for arm, control in (
            ("bounded_graph", "graph"),
            ("bounded_graph", "bounded_shape"),
            ("bounded_shape", "shape"),
        ):
            group = [
                v
                for v in read("bounded_centers_overlap")
                if (v["support"], v["method"], v["control"]) == (tag, arm, control)
            ]
            assert len(group) == 4 and sum(r["n"] for r in group) == n
            for m, t in ((arm, "gain"), (control, "loss")):
                for k in ("verified", "joint"):
                    assert (
                        sum(v[k + "_" + t] + v[k + "_both"] for v in group)
                        == g[tag, m][k]
                    )


def test_supplement_preserves_the_registered_successes():
    results = read("bounded_centers_crossings")
    assert results[:3] == read("curve_assignment_crossings")
    scores = {
        r["method"]: r for r in read("bounded_centers_scores") if r["support"] == "all"
    }
    assert len(results) == len(scores) == 5
    for r in results:
        s = scores[r["method"]]
        assert r["screened"] == s["valid"] - s["t1_fail"]
        assert r["verified"] == s["verified"] and r["joint"] == s["joint"]
        assert r["crossed"] == r["present_before"] <= r["intersections"]
        assert r["simplified"] == r["verified_crossed"] == r["joint_crossed"] == 0
    assert sum(r["screened"] for r in results) == 2097
    assert sum(r["crossed"] for r in results) == 19
