from tests.test_degree_forest_tables import records


def test_forced_panel_availability():
    rows = records("forced_panel_scores")
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 28
    original = [
        r for r in records("repeated_presence_scores") if r["method"] == "height"
    ]
    metrics = set(rows[0]) - {"group", "method", "n"}
    for r in rows:
        assert (
            r["n"]
            >= r["valid"]
            >= r["both"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_named"]
        )
        assert r["valid"] >= r["complete"] >= r["named"] >= r["exact_named"]
        assert min(r["stitches"], r["panels"]) >= r["both"]
        assert r["panels"] >= r["roster"]
    for old in original:
        g = old["group"]
        h = t[g, "height"]
        assert all(h[m] == old[m] for m in h.keys() & old.keys())
        prev = h
        for i in range(1, 4):
            attempt = t[g, f"rank{i}"]
            union = t[g, f"union{i}"]
            assert all(
                max(prev[m], attempt[m]) <= union[m] <= prev[m] + attempt[m]
                for m in metrics
            )
            prev = union
    effects = records("forced_panel_effects")
    assert len(effects) == 4 * 3 * len(metrics)
    for e in effects:
        g, k, m = e["group"], e["method"], e["metric"]
        h = t[g, "height"]
        assert e["gain"] - e["loss"] == t[g, k][m] - h[m]
        assert e["loss"] <= h[m] and e["gain"] <= h["n"] - h[m]
        if k == "rank1":
            assert h[m] + e["gain"] == t[g, "union1"][m]
    gate = {
        m: t["novel", "union3"][m] - t["novel", "height"][m]
        for m in ("incidence", "oriented")
    }
    assert records("forced_panel_gate") == [
        {**gate, "advance": int(gate["incidence"] >= 3 and gate["oriented"] >= 2)}
    ]


def test_omissions_account_for_every_attempt():
    rows = records("forced_panel_causes")
    t = {(r["group"], r["rank"], r["suggestion"]): r for r in rows}
    assert len(t) == len(rows) == 32
    for r in rows:
        assert r["attempts"] == sum(
            r[k]
            for k in (
                "failed",
                "panel_under",
                "panel_over",
                "stitch_under",
                "stitch_over",
                "connection",
                "order",
                "signed",
            )
        )
        assert (
            r["graph_gain"] <= r["order"] + r["signed"]
            and r["signed_gain"] <= r["signed"]
        )
        assert r["displaced"] >= r["moved"]
        assert r["exact_set"] + r["still_missing"] + r["failed"] <= r["attempts"]
        if not r["rank"]:
            for k in r.keys() - {"group", "rank", "suggestion"}:
                assert r[k] == sum(
                    t[r["group"], j, r["suggestion"]][k] for j in (1, 2, 3)
                )
    for r in records("repeated_presence_ranks"):
        if r["method"] != "panels":
            continue
        g = r["group"]
        assert t[g, 1, "true"]["attempts"] == r["top1"]
        assert t[g, 0, "true"]["attempts"] == r["top3"]
        assert t[g, 0, "true"]["attempts"] + t[g, 0, "other"]["attempts"] == 3 * r["n"]


def test_prior_pool_overlap():
    rows = records("forced_panel_overlap")
    sets = records("forced_panel_scope")
    assert len(rows) == 48
    control = {(r["group"], r["method"]): r for r in records("forced_panel_scores")}
    for z in sets:
        assert all(
            next(
                r
                for r in rows
                if all(r[k] == z[k] for k in ("group", "metric", "available"))
            )[k]
            == z[k]
            for k in z
        )
    for g in ("all", "unseen", "novel", "missing"):
        for m in ("incidence", "oriented", "exact", "named"):
            sub = [r for r in rows if r["metric"] == m and r["group"] == g]
            assert sum(r["n"] for r in sub) == control[g, "height"]["n"]
            for j in (1, 2, 3):
                assert sum(r[f"prefix{j}"] for r in sub) == control[g, f"union{j}"][m]
            for r in sub:
                if r["available"] == "height":
                    assert r["prefix3"] == r["n"] == control[g, "height"][m]
                else:
                    assert (
                        max(r["via_hit"], r["via_other"])
                        <= r["prefix3"]
                        <= r["via_hit"] + r["via_other"]
                    )


def test_residual_counts():
    rows = records("forced_panel_residuals")
    assert len(rows) == 8
    for z in records("forced_panel_causes"):
        if z["rank"] or z["suggestion"] != "true":
            continue
        sub = [r for r in rows if r["group"] == z["group"]]
        assert {r["exact_set"] for r in sub} == {0, 1}
        assert sum(r["attempts"] for r in sub) == z["stitch_under"] + z["stitch_over"]
        for r in sub:
            assert r["images"] <= r["attempts"]
            assert (
                r["all_preexisting"]
                <= r["only_elsewhere"]
                <= r["attempts"] - r["only_group"]
            )
            assert r["unchanged"] + r["introduced"] <= r["elsewhere"]
            assert (
                r["crossing"] + r["inside"] + r["elsewhere"]
                == r["loops"] + r["distinct"]
                == r["lost"] + r["extra"]
            )
