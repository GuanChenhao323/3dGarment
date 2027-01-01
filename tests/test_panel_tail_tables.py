from tests.test_degree_forest_tables import records


def test_tail_reproduces_comparable_height_and_independent_vocabulary():
    rows = records("panel_tail_scores")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(t) == len(rows) == 9
    bound = {
        r["support"]: r
        for r in records("typed_vocabulary_limit")
        if r["mode"] == "sewn"
    }
    old = {
        r["group"]: r
        for r in records("panel_cycles_scores")
        if r["version"] == "physical" and r["arm"] == "height"
    }
    for (g, k), r in t.items():
        assert r["n"] == bound[g]["n"] == old[g]["n"]
        assert r["valid"] == r["short"] + r["excess"] + r["stitches"]
        assert (
            r["full"]
            <= r["directed"]
            <= r["kind"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["panels"], r["stitches"])
            <= r["valid"]
            <= r["n"]
        )
        assert r["exact"] <= r["oriented"] <= bound[g]["structure"]
        assert (
            max(r["full"], r["lookup_full"]) <= r["possible_full"] <= bound[g]["full"]
        )
        assert (
            max(r["possible_full"], r["directed"], r["lookup_directed"])
            <= r["possible_directed"]
            <= min(r["oriented"], bound[g]["side"])
        )
        if k == "height":
            for m in set(r) & set(old[g]):
                assert r[m] == old[g][m]


def test_tail_transitions_and_gate():
    tab = {(r["group"], r["arm"]): r for r in records("panel_tail_scores")}
    events = {
        (r["group"], r["arm"], r["control"]): r for r in records("panel_tail_events")
    }
    assert len(events) == 9
    rows = records("panel_tail_pairs")
    assert len(rows) == 81
    for r in rows:
        g, m = r["group"], r["metric"]
        a, b = (tab[g, r[k]] for k in ("arm", "control"))
        e = events[g, r["arm"], r["control"]]
        d = a[m] - b[m]
        assert d == r["gain"] - r["loss"]
        assert r["delta_ppm"] == round(1e6 * d / a["n"])
        if m == "oriented":
            assert a[m] - r["gain"] == b[m] - r["loss"] == e["shared_signed"]
        if m == "full":
            for k in ("gain", "loss"):
                assert r[k] == sum(v for m, v in e.items() if m.startswith(k + "_"))
            assert r["gain"] + r["loss"] + e["tie"] == a["n"]
    (gate,) = records("panel_tail_gate")
    for f, g, m, b in [
        ("unseen_signed", "unseen", "oriented", "height"),
        ("novel_signed", "novel", "oriented", "height"),
        ("vs_permuted", "unseen", "oriented", "permuted"),
        ("unseen_full", "unseen", "full", "height"),
        ("all_full", "all", "full", "height"),
    ]:
        assert gate[f] == tab[g, "incident"][m] - tab[g, b][m]
    assert gate["replicate"] == int(
        gate["unseen_signed"] >= 4
        and gate["vs_permuted"] > 0
        and gate["novel_signed"] > 0
        and min(gate["all_full"], gate["unseen_full"]) >= 0
    )
