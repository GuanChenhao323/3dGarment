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


def test_named_loss_changes():
    rows = read("riskloss_scores")
    keys = {(z["support"], z["method"], z["control"]) for z in rows}
    assert len(keys) == len(rows) == 12
    for r in rows:
        assert float(r["predicted"]) >= 0
        assert r["better"] + r["worse"] <= r["n"]
        loss = r["edges"] if r["loss"] == "signed" else (r["edges"] + r["commands"]) / 2
        assert float(r["observed"]) == r["panel"] + loss
    for tag in ("all", "unseen", "novel"):
        a, b, c, d = (
            next(
                z
                for z in rows
                if (z["support"], z["method"], z["control"]) == (tag, m, k)
            )
            for m, k in [
                ("address", "base_typed"),
                ("joint", "base_typed"),
                ("joint", "read"),
                ("read", "address"),
            ]
        )
        for key in ("panel", "edges", "commands"):
            assert b[key] == a[key] + d[key] + c[key]
        assert d["edges"] == d["panel"] == 0
        if tag == "all":
            assert [float(z["observed"]) for z in (a, b, c, d)] == [-162, -104, 45, -5]
