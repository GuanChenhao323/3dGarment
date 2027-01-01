from tests.test_degree_forest_tables import records


def test_scope_matches_three_independent_summaries():
    prior = {(r["group"], r["arm"]): r for r in records("proposal_vote_scores")}
    control = {
        r["group"]: r
        for r in records("repeated_presence_scores")
        if r["method"] == "height"
    }
    ranks = {
        r["group"]: r
        for r in records("repeated_presence_ranks")
        if r["method"] == "panels"
    }
    rows = records("forced_panel_scope")
    assert len(rows) == 12
    for g, h in control.items():
        subsets = {r["available"]: r for r in rows if r["group"] == g}
        assert len(subsets) == 3
        assert sum(r["n"] for r in subsets.values()) == h["n"]
        assert subsets["height"]["n"] == h["incidence"]
        if (g, "any") in prior:
            assert h["n"] - subsets["uncovered"]["n"] == prior[g, "any"]["incidence"]
        for r in subsets.values():
            assert (
                sum(
                    r[m]
                    for m in (
                        "exact",
                        "no_block",
                        "outside",
                        "more_missing",
                        "replace",
                        "insert",
                    )
                )
                == r["n"]
            )
            assert (
                r["first"]
                <= r["three"]
                == r["more_missing"] + r["replace"] + r["insert"]
            )
        assert sum(r["exact"] for r in subsets.values()) == h["roster"]
        assert sum(r["first"] for r in subsets.values()) == ranks[g]["top1"]
        assert (
            sum(r["outside"] + r["three"] for r in subsets.values())
            == ranks[g]["cases"]
        )
