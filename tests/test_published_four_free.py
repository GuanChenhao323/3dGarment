from tests.test_plan_evidence_tables import read


def test_drawn_plan_union_and_controls():
    scores = read("fourfree_scores")
    by = {(r["support"], r["method"]): r for r in scores}
    assert len(by) == len(scores) == 48
    original = {(r["support"], r["method"]): r for r in read("budget_scores")}
    free = {r["support"]: r for r in read("mchoice_scores") if r["method"] == "free"}
    for (s, m), r in by.items():
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42, "opportunity": 59}[s]
        assert (
            r["exact_joint"]
            <= r["joint"]
            <= r["verified"]
            <= r["cut"]
            <= r["length"]
            <= r["complete"]
            <= r["stitches"]
            <= r["n"]
        )
        assert r["joint"] <= r["full_rule"] <= r["complete"]
        if m == "joint" and s in free:
            for k in (
                "incidence",
                "exact",
                "oriented",
                "complete",
                "verified",
                "full_rule",
                "joint",
                "exact_joint",
            ):
                assert r[k] == free[s][k]
        label = "union" if m == "best4" else m
        if (s, label) in original:
            for k in ("stitches", "both", "incidence", "oriented", "exact"):
                assert r[k] == original[s, label][k]
        for k, v in r.items():
            if isinstance(v, int):
                assert v <= by[s, "best4"][k]
                if m == "joint":
                    assert v == by[s, "rank1"][k]
                if m.startswith("best"):
                    j = int(m[-1])
                    assert v >= by[s, "best" + str(j - 1) if j > 2 else "joint"][k]
                    assert v >= by[s, "rank" + str(j)][k]
    assert by["opportunity", "joint"]["incidence"] == 0
    assert by["opportunity", "best4"]["incidence"] == 59


def test_counts_and_failures_cover_every_path():
    by = {(r["support"], r["method"]): r for r in read("fourfree_scores")}
    paths = read("fourfree_paths")
    assert len(paths) == 20
    for r in paths:
        s = r["support"]
        assert r["graded_alt"] == sum(
            r[k]
            for k in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
        assert r["graded_alt"] <= r["stitches"] <= r["paths"]
        if r["selection"] == "alternative":
            assert r["stitches"] == r["graded_alt"]
            assert r["paths"] == 3 * by[s, "joint"]["n"]
        if r["selection"] == "all":
            assert r["paths"] == 4 * by[s, "joint"]["n"]
            for k in (
                "stitches",
                "incidence",
                "exact",
                "complete",
                "full_rule",
                "verified",
                "joint",
                "exact_joint",
            ):
                assert r[k] == sum(by[s, "rank" + str(j)][k] for j in range(1, 5))
    pairs = read("fourfree_pairs")
    assert len(pairs) == 192
    for r in pairs:
        s, m, k = r["support"], r["method"], r["metric"]
        assert by[s, m][k] - by[s, "joint"][k] == r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= r["n"]
        if m.startswith("best"):
            assert r["loss"] == 0
    causes = read("fourfree_causes")
    for s in ("all", "unseen", "novel", "opportunity"):
        g = [r for r in causes if r["support"] == s]
        assert len(g) == 4 and sum(r["n"] for r in g) == by[s, "joint"]["n"]
        for k in (
            "incidence",
            "complete",
            "verified",
            "joint",
            "exact_joint",
            "full_rule",
        ):
            assert (
                sum(r[k + "_gain"] for r in g) == by[s, "best4"][k] - by[s, "joint"][k]
            )
