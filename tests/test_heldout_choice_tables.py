from tests.test_degree_forest_tables import records


def test_heldout_training():
    a, b = records("heldout_choice_training")
    assert a["n"] == 2000 and b["n"] == 500
    assert a["group"] == "training" and b["group"] == "development"
    for r in (a, b):
        assert (
            r["attempts"] == r["compiled"] + r["limit"] + r["infeasible"] <= 3 * r["n"]
        )
        assert r["compiled"] == r["gain"] + r["loss"] + r["tie"]
        assert r["n"] >= r["valid"] >= r["available"] >= r["base"]
        assert r["available"] - r["base"] <= r["gain"]
        assert r["no_option"] >= r["n"] - r["compiled"]
    full = next(
        r
        for r in records("count_transition_scores")
        if r["group"] == "all" and r["method"] == "whole"
    )
    assert all(b[k] == full[k] for k in ("compiled", "attempts", "limit", "infeasible"))
    assert b["available"] == full["incidence"]


def test_heldout_choice_tables():
    rows = records("heldout_choice_scores")
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 16
    for ref in records("count_challenge_scores"):
        if ref["method"] == "height":
            assert all(t[ref["group"], "height"][m] == ref[m] for m in ref)
    for pool in records("count_transition_scores"):
        if pool["method"] != "whole":
            continue
        for method in ("height", "structural", "commands", "shuffle"):
            r = t[pool["group"], method]
            assert r["available"] == pool["added"]
            assert r["n"] == r["valid"] >= r["changed"] + r["empty"]
            for m in (
                "stitches",
                "incidence",
                "oriented",
                "exact",
                "named",
                "exact_named",
            ):
                assert r[m] <= pool[m]
    pairs = records("heldout_choice_pairs")
    assert len(pairs) == 168
    for r in pairs:
        g, k, c, m = (r[j] for j in ("group", "method", "control", "metric"))
        net = t[g, k][m] - t[g, c][m]
        assert net == r["gain"] - r["loss"]
        if c == "height":
            assert r["gain"] + r["loss"] <= t[g, k]["changed"]
            if m == "incidence":
                assert r["gain"] <= t[g, k]["available"]
        if c == "structural":
            assert r["gain"] + r["loss"] <= t[g, k]["different"]
        if g == "all":
            assert r["groups"] == 325 and r["delta_ppm"] == 2000 * net
    for r in records("heldout_choice_gate"):
        k = r["method"]
        a = t["novel", k]["incidence"]
        assert r["novel"] == int(a >= t["novel", "height"]["incidence"] + 2)
        assert r["beats_shuffle"] == int(a > t["novel", "shuffle"]["incidence"])
        for m in ("incidence", "oriented", "named"):
            assert r[m] == int(t["all", k][m] >= t["all", "height"][m])
        assert r["advance"] == int(
            all(
                r[m]
                for m in ("novel", "beats_shuffle", "incidence", "oriented", "named")
            )
        )
        assert r["command_gain"] == int(
            k == "commands" and a > t["novel", "structural"]["incidence"]
        )
