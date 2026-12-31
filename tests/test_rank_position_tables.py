from tests.test_degree_forest_tables import records


def test_readers_and_rank_support():
    rows = records("rank_position")
    t = {(r["group"], r["policy"]): r for r in rows}
    ctr = {
        r["group"]: r
        for r in records("rank_transfers")
        if r["arm"] == "joint" and r["policy"] == "source"
    }
    lim = {
        r["group"]: r for r in records("rank_transfer_limits") if r["arm"] == "joint"
    }
    prior = {
        r["group"]: r for r in records("endpoint_supervision") if r["arm"] == "joint"
    }
    s = {r["group"]: r for r in records("rank_position_support")}
    assert len(t) == len(rows) == 18 and len(s) == 3
    for (g, k), r in t.items():
        if k == "source":
            assert not r["changed"]
            for tab in (ctr, prior):
                assert all(
                    r[m] == tab[g][m] for m in r.keys() & tab[g].keys() if m != "panels"
                )
        assert r["n"] == s[g]["n"] == ctr[g]["n"]
        assert s[g]["active"] >= r["panels"] >= r["changed"]
        assert 0 <= r["larger"] <= r["panels"]
        assert r["n"] >= r["changed"] >= 0
        assert r["oriented"] == prior[g]["oriented"] >= r["exact"]
        assert r["complete"] >= r["roles"] >= r["named"] >= 0
        assert r["complete"] >= r["mode_roles"] >= r["mode_named"] >= 0
        assert r["complete"] >= r["flip"] >= 0
        assert r["match"] >= r["side_hits"] >= r["hits"]
        for m in ("complete", "roles", "named", "mode_named"):
            v = "" if m == "complete" else "_" + m
            assert (
                lim[g]["rank" + v] >= s[g]["pool" + v] >= s[g]["near" + v] >= ctr[g][m]
            )
            assert r[m] <= s[g][("pool" if k == "shift" else "near") + v]
    pairs = records("rank_position_pairs")
    assert len(pairs) == 216
    for p in pairs:
        g, a, b, m = (p[k] for k in ("group", "policy", "control", "metric"))
        x, y = t[g, a], t[g, b]
        assert x[m] - y[m] == p["higher"] - p["lower"]
        assert p["delta"] == round(1000000 * (x[m] - y[m]) / x["n"])
        assert p["higher"] + p["lower"] <= min(x["n"], x["changed"] + y["changed"])
        if m == "oriented":
            assert p["higher"] == p["lower"] == 0

    def diff(k, b="source", m="named", g="all"):
        return t[g, k][m] - t[g, b][m]

    def candidate(k):
        return (
            diff(k) >= 3
            and diff(k, g="unseen") >= 1
            and min(diff(k, m="complete"), diff(k, m="exact")) >= 0
        )

    role = (
        candidate("role")
        and diff("role", "partner") >= 3
        and diff("role", "mode") >= 3
        and diff("role", "shift") >= 1
    )
    second = not role and candidate("partner") and diff("partner", "image") >= 3
    assert records("rank_position_gate") == [
        {"role": int(role), "partner": int(second)}
    ]
