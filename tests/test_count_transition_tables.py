from tests.test_degree_forest_tables import records


def test_count_transition_coverage():
    prior = {(r["group"], r["method"]): r for r in records("count_challenge_scores")}
    rows = records("count_transition_scores")
    assert len({(r["group"], r["method"]) for r in rows}) == len(rows) == 12
    for r in rows:
        before = prior[r["group"], "height"]
        assert (
            before["n"]
            == r["n"]
            == r["valid"]
            >= r["stitches"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_named"]
        )
        assert (
            r["n"]
            >= r["same"]
            >= r["needed"]
            >= r["in_bank"]
            >= r["shortlist"]
            >= r["realized"]
        )
        assert r["attempts"] == r["compiled"] + r["infeasible"] + r["limit"]
        assert r["attempts"] <= min(3 * r["n"], r["eligible"])
        assert r["named"] >= r["exact_named"]
        assert all(r[m] >= before[m] for m in before.keys() - {"group", "method"})
        assert (
            r["incidence"] - before["incidence"]
            == r["added"]
            >= max(r["beyond"], r["joint"], r["first_gain"])
        )
        assert r["first_loss"] <= before["incidence"]
        assert r["oriented"] - before["oriented"] == r["new_signed"]
        assert (
            r["added"] - r["beyond"]
            <= prior[r["group"], "available"]["incidence"] - before["incidence"]
        )
        if r["method"] == "single":
            assert r["joint"] == 0


def test_count_transition_decision():
    novel = {
        r["method"]: r
        for r in records("count_transition_scores")
        if r["group"] == "novel"
    }
    gate = records("count_transition_gate")
    assert set(novel) == {r["method"] for r in gate} == {"single", "connected", "whole"}
    for g in gate:
        r = novel[g["method"]]
        assert g["eligible"] == int(
            r["added"] >= 3 and r["new_signed"] >= 2 and r["beyond"] >= 2
        )
        assert g["advance"] == int(
            g["eligible"]
            and (g["method"] == "single" or r["added"] > novel["single"]["added"])
        )
