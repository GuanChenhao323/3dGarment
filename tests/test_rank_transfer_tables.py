from tests.test_degree_forest_tables import records


def test_coverage():
    rows = records("rank_transfers")
    ix = {(r["group"], r["arm"], r["policy"]): r for r in rows}
    src = {(r["group"], r["arm"]): r for r in records("endpoint_supervision")}
    lim = {(r["group"], r["arm"]): r for r in records("rank_transfer_limits")}
    assert len(ix) == len(rows) == 60 and len(lim) == len(src) == 12
    for (g, a), r in src.items():
        q = ix[g, a, "source"]
        assert all(q[m] == r[m] for m in q.keys() & r.keys())
        assert q["moved"] == q["changed"] == 0
        l = lim[g, a]
        assert (
            r["n"]
            == l["n"]
            >= l["slots"]
            >= l["degree"]
            >= l["rank"]
            >= l["fixed"]
            >= r["complete"]
        )
        for m in ("", "_roles", "_named", "_flip", "_mode_named"):
            base = q[m[1:] if m else "complete"]
            assert l["rank" + m] >= l["fixed" + m] >= base
            assert l["rank" + m] >= l["menu" + m] >= base
        for pre in ("rank", "menu", "fixed"):
            assert l[pre] >= l[pre + "_roles"] >= l[pre + "_named"] >= 0
            assert l[pre] >= l[pre + "_flip"] >= 0
            assert l[pre] >= l[pre + "_mode_named"] >= 0
            if pre != "rank":
                assert l[pre] - q["complete"] >= l[pre + "_named"] - q["named"]
    contrasts = records("rank_transfer_pairs")
    assert (
        len(contrasts)
        == len({(p["group"], p["arm"], p["policy"], p["metric"]) for p in contrasts})
        == 288
    )
    for p in contrasts:
        g, a, c, m = (p[k] for k in ("group", "arm", "policy", "metric"))
        x, y = ix[g, a, c], ix[g, a, "source"]
        assert x[m] - y[m] == p["higher"] - p["lower"]
        assert p["delta"] == round(1000000 * (x[m] - y[m]) / x["n"])
        assert p["higher"] + p["lower"] <= x["moved"] <= x["changed"] <= x["n"]
        assert lim[g, a]["menu"] >= x["complete"] >= x["roles"] >= x["named"]
        if m != "mode_roles":
            assert lim[g, a]["menu" + ("_" + m if m != "complete" else "")] >= x[m]
        assert x["match"] >= x["side_hits"] >= x["hits"]
        assert x["match"] >= x["mode_sides"] >= x["mode_hits"]
        assert x["complete"] >= x["mode_roles"] >= x["mode_named"]

    def d(g, k):
        return lim[g, "joint"][k + "_named"] - src[g, "joint"]["named"]

    def gain(g, m):
        return ix[g, "joint", "vote"][m] - ix[g, "joint", "source"][m]

    broad = d("all", "rank") >= 10 and d("unseen", "rank") >= 2
    menu = d("all", "menu") >= 5 and d("unseen", "menu") >= 1
    draw = (
        menu
        and gain("all", "named") >= 3
        and gain("unseen", "named") >= 1
        and min(gain("all", m) for m in ("flip", "complete")) >= 0
    )
    assert records("rank_transfer_gate") == [
        {"broad": int(broad), "menu": int(menu), "draw": int(draw)}
    ]
