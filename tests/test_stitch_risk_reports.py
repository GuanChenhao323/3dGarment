from tests.test_plan_evidence_tables import read


def test_scores_and_original_plan():
    scores = {(z["support"], z["method"]): z for z in read("riskedge_scores")}
    assert len(scores) == 12
    prior = [r for r in read("seamgate_scores") if r["method"] == "base_typed"]
    assert len(prior) == 3
    for old in prior:
        tag = old["support"]
        assert all(scores[tag, "base_typed"][k] == v for k, v in old.items())
        left, right = scores[tag, "address"], scores[tag, "read"]
        for key in (
            "n",
            "valid",
            "panels",
            "stitches",
            "both",
            "incidence",
            "oriented",
            "exact",
            "match",
        ):
            assert left[key] == right[key]
    for row in scores.values():
        assert (
            row["n"]
            >= row["valid"]
            >= row["both"]
            >= row["incidence"]
            >= row["oriented"]
            >= row["kind"]
            >= row["donor"]
            >= row["full"]
        )
        assert row["oriented"] >= row["exact"]
        assert row["match"] >= row["three"]
    effects = read("riskedge_effects")
    assert len(effects) == 96
    for r in effects:
        a = scores[r["support"], r["method"]]
        b = scores[r["support"], r["control"]]
        k = r["metric"]
        assert a[k] - b[k] == r["gain"] - r["loss"]
        assert a["n"] == b["n"] == r["n"]
        moves = r["gain"] + r["loss"]
        assert moves <= a["n"]
        if r["control"] == "address":
            assert moves <= a["changed_read"]
            if k in ("both", "incidence", "oriented", "exact"):
                assert not moves
        if r["control"] == "read":
            assert moves <= a["changed_draw"]
