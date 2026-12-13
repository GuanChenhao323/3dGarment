from tests.test_completed_tables import rows


def test_restart():
    data = rows("panel_restarts")
    before = {
        (r["support"], r["input"], r["method"]): r for r in rows("contact_order_scores")
    }
    assert len(data) == 32
    for r in data:
        b = before[r["support"], r["input"], r["method"]]
        assert r["n"] == b["n"]
        assert r["eligible"] == b["edges1"] == r["forced1"] <= r["starts"]
        assert r["prior"] == b["panel1"] <= r["eligible"]
        for k in ("free", "forced"):
            assert 0 <= r[k + "2"] <= r[k + "_edges"] <= r[k + "1"] <= r["eligible"]
        assert r["gain"] - r["loss"] == r["forced2"] - r["free2"]


def test_blind():
    data = rows("panel_boundary_scores")
    scores = {(r["support"], r["input"], r["method"], r["policy"]): r for r in data}
    assert len(data) == len(scores) == 36
    for (s, arm, m, k), r in scores.items():
        assert r["n"] == (112 if s == "all" else 16)
        assert 0 <= r["best"] <= r["eight"] <= r["pool"] <= r["first"] <= r["n"]
        assert r["pool"] <= r["available"] <= r["n"]
        assert r["available"] <= r["pairs"]
        assert r["lengths"] <= r["slots"] <= 8 * r["n"]
        if arm == "original" and s == "all":
            for col in list(r)[5:]:
                assert r[col] == sum(
                    v[col]
                    for (group, a, t, p), v in scores.items()
                    if a == arm and m == t and k == p and group != "all"
                )
    changes = rows("panel_boundary_moves")
    assert len(changes) == 72
    for v in changes:
        a, b = (
            scores[v["support"], v["input"], v["method"], k]
            for k in ("ranked", "stratified")
        )
        assert a["slots"] == b["slots"] and a["lengths"] <= b["lengths"]
        assert v["gain"] + v["loss"] + v["tie"] == a["n"] == v["n"]
        assert v["gain"] - v["loss"] == b[v["metric"]] - a[v["metric"]]
