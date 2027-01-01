from tests.test_degree_forest_tables import records


def test_whole_program_ceiling():
    rows = records("transition_instruction_counts")
    t = {(r["group"], r["pool"], r["resolution"], r["reader"]): r for r in rows}
    assert len(rows) == len(t) == 72
    w = {
        r["group"]: r
        for r in records("count_transition_scores")
        if r["method"] == "whole"
    }
    h = {
        r["group"]: r
        for r in records("count_challenge_scores")
        if r["method"] == "height"
    }
    for (g, p, m, k), r in t.items():
        measure = "oriented" if m == "sewn" else "exact"
        assert (
            r["n"]
            >= r["graph"]
            >= r["structure"]
            >= r["kind"]
            >= r["side"]
            >= r["full"]
        )
        if p == "gains":
            assert r["n"] == r["graph"] == w[g]["added"]
        else:
            a = (w if p == "whole" else h)[g]
            assert (
                r["n"] == a["n"]
                and r["structure"] == a[measure]
                and r["graph"] == a["incidence"]
            )
        if k == "equal":
            assert r["kind"] == r["side"] == r["full"]
        for j in ("structure", "kind", "side", "full"):
            assert t[g, p, "sewn", k][j] >= t[g, p, "exact", k][j]
            assert (
                t[g, "whole", m, k][j]
                >= t[g, "height", m, k][j] + t[g, "gains", m, k][j]
            )
    pairs = records("transition_instruction_pairs")
    assert len(pairs) == 24
    for r in pairs:
        key = r["group"], r["pool"], r["resolution"]
        assert r["n"] == sum(r[j] for j in ("both", "predicted", "mode", "neither"))
        assert t[(*key, "operations")]["full"] == r["both"] + r["predicted"]
        assert t[(*key, "mode")]["full"] == r["both"] + r["mode"]
