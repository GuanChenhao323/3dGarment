from tests.test_plan_evidence_tables import read


def test_reproduce_every_height_total_and_decision():
    scores = {(r["group"], r["arm"]): r for r in read("panel_tuple_scores")}
    assert len(scores) == 12
    old = {r["group"]: r for r in read("height_scores") if r["arm"] == "height"}
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        assert scores[g, "height"] == old[g]
        for arm in ("height", "repeat", "address", "incident"):
            row = scores[g, arm]
            assert row["valid"] + row["failed"] == row["n"] == n
            assert (
                row["exact"]
                <= row["oriented"]
                <= row["incidence"]
                <= row["both"]
                <= min(row["panels"], row["stitches"])
            )
            assert row["named"] + row["wrong"] + row["missing"] == n
            assert row["hits"] <= row["match"] <= min(row["pred"], row["target"])
    pairs = read("panel_tuple_pairs")
    assert len(pairs) == 108
    for p in pairs:
        a, b = [scores[p["group"], p[k]] for k in ("arm", "control")]
        m = p["metric"]
        assert p["gain"] - p["loss"] == a[m] - b[m]
        assert p["gain"] + p["loss"] <= a["n"]
        assert p["delta"] == round(1e6 * (a[m] - b[m]) / a["n"])
        assert p["lo"] <= p["hi"] and 1 < p["groups"] <= a["n"]
    gates = read("panel_tuple_gate")
    assert len(gates) == 2
    for r in gates:
        arm = r["arm"]
        u = scores["all", arm]
        c = scores["all", "height"]
        assert r["novel"] == (
            scores["novel", arm]["incidence"]
            >= 2 + max(scores["novel", k]["incidence"] for k in ("height", "repeat"))
        )
        assert r["order"] == (u["oriented"] >= c["oriented"])
        assert r["program"] == (u["named"] >= c["named"])
        assert r["valid"] == (u["failed"] <= c["failed"])
        assert r["qualifies"] == all(
            r[k] for k in ("novel", "order", "program", "valid")
        )
    assert sum(r["selected"] for r in gates) == int(any(r["qualifies"] for r in gates))
