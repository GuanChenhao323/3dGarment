from tests.test_degree_forest_tables import records


def test_common_and_independent():
    rows = records("rank_selector")
    t = {(r["group"], r["policy"]): r for r in rows}
    src = {r["group"]: r for r in records("rank_position") if r["policy"] == "source"}
    cap = {(v["group"], v["policy"]): v for v in records("rank_donors")}
    assert len(t) == len(rows) == 15
    for (g, k), v in t.items():
        c = cap[
            g,
            {
                "source": "source",
                "common": "all16",
                "shift": "all16",
                "separate": "any",
                "subset": "one",
            }[k],
        ]
        assert v["n"] == c["n"] and v["oriented"] == src[g]["oriented"] >= v["exact"]
        if k == "source":
            assert all(v[m] == src[g][m] for m in v.keys() & src[g].keys())
        for m in ("complete", "roles", "flip", "named", "mode_named"):
            assert v[m] <= c[m]
        assert v["complete"] >= v["roles"] >= v["named"] >= 0
        assert v["complete"] >= v["mode_roles"] >= v["mode_named"] >= 0
        assert v["complete"] >= v["flip"] >= 0
        assert v["panels"] >= v["changed"] >= v["moved"] >= 0
        assert v["match"] >= v["side_hits"] >= v["hits"]
    pairs = records("rank_selector_pairs")
    assert (
        len(pairs)
        == len({(p["group"], p["policy"], p["control"], p["metric"]) for p in pairs})
        == 216
    )
    for p in pairs:
        g, a, b, m = (p[k] for k in ("group", "policy", "control", "metric"))
        x, y = t[g, a], t[g, b]
        assert x[m] - y[m] == p["higher"] - p["lower"]
        assert p["delta"] == round(1000000 * (x[m] - y[m]) / x["n"])
        counter = "changed" if m == "exact" else "moved"
        assert p["higher"] + p["lower"] <= min(x["n"], x[counter] + y[counter])
        if m == "oriented":
            assert p["higher"] == p["lower"] == 0

    def check(k):
        q = t["all", k]
        return int(
            q["named"]
            >= max(
                t["all", "source"]["named"] + 3,
                t["all", "separate"]["named"] + 3,
                t["all", "shift"]["named"] + 1,
            )
            and t["unseen", k]["named"] > t["unseen", "source"]["named"]
            and q["exact"] >= 211
            and q["complete"] >= 158
        )

    assert records("rank_selector_gate") == [
        {k: check(k) for k in ("common", "subset")}
    ]
