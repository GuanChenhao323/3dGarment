from tests.test_degree_forest_tables import records


def test_cover_set_conservation():
    rows = records("cover_count_scores")
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(rows) == len(t) == 16
    for z in records("repeated_presence_scores"):
        if z["method"] != "height":
            continue
        h = t[z["group"], "height"]
        assert all(h[k] == z[k] for k in h.keys() & z.keys())
    sizes = {r["group"]: r for r in records("cover_count_sizes")}
    assert len(sizes) == 4
    for r in rows:
        s = sizes[r["group"]]
        assert (
            s["solved"] + s["local"] + s["length"] + s["contraction"]
            == s["n"]
            == r["n"]
        )
        assert s["solved"] >= s["mode_gt_half"]
        assert s["max_joined"] <= 1500000
        assert (
            r["valid"]
            >= r["stitches"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_named"]
        )
        assert r["exact_named"] <= r["named"] <= r["valid"]
        assert r["solved_valid"] == s["solved"]
        for k, v in r.items():
            if k.startswith("solved_"):
                assert v <= r[k[7:]]
                if r["method"] != "height":
                    assert v == r[k[7:]]
    pairs = records("cover_count_pairs")
    assert len(pairs) == 84
    for z in pairs:
        g, m, k = z["group"], z["metric"], z["control"]
        assert t[g, "cover"][m] - t[g, k][m] == z["gain"] - z["loss"]
        assert z["gain"] + z["loss"] <= t[g, k]["n"]
    q = t["novel", "cover"]["incidence"]
    z = {
        "novel": int(
            q >= t["novel", "height"]["incidence"] + 2
            and q > max(t["novel", k]["incidence"] for k in ("local", "shift"))
        )
    }
    for m in ("incidence", "oriented", "named"):
        z[m] = int(t["all", "cover"][m] >= t["all", "height"][m])
    assert records("cover_count_gate") == [{**z, "advance": int(all(z.values()))}]


def test_no_disappearing_pair_errors():
    rows = records("cover_count_errors")
    t = {(r["group"], r["method"], r["subset"]): r for r in rows}
    assert len(t) == len(rows) == 48
    for (g, k, p), r in t.items():
        h = t[g, "height", p]
        assert r["solved"] == h["solved"]
        assert r["old"] == h["wrong"]
        assert r["wrong"] == r["old"] - r["fixed"] + r["broken"]
        assert r["changed"] >= r["fixed"] + r["broken"]
        assert r["under"] + r["over"] >= r["wrong"]
        assert (
            r["supported"]
            == r["prefers_truth"] + r["prefers_old"] + r["tie"]
            <= r["old"]
        )
        assert r["prefers_fixed"] <= min(r["fixed"], r["prefers_truth"])
        if p == "missing":
            assert r["changed"] == r["over"] == 0 and r["under"] == h["under"]
        if p == "extra":
            assert r["under"] == 0
        if k != "height":
            assert r["supported"] == t[g, "cover", p]["supported"]
