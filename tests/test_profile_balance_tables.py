from collections import Counter

from tests.test_degree_forest_tables import records


def test_usage():
    data = records("profile_weight_exposure")
    (summary,) = records("profile_weight_summary")
    assert 0 < summary["different"] <= summary["changed"] <= 10000
    assert 0 < float(summary["ess"]) <= 10000 and 0 < float(
        summary["min"]
    ) <= 1 <= float(summary["max"])
    for k in ("n", "permuted", "rare"):
        assert abs(sum(float(r[k]) for r in data) - summary["n"]) < 1e-5
    assert (
        summary["n"] == 10000
        and summary["strata"] == 545
        and summary["profiles"] == 1703
    )


def test_rare_and_permuted():
    rows = records("profile_balance")
    ix = {(v["group"], v["arm"]): v for v in rows}
    assert len(ix) == len(rows) == 9
    for src in ("endpoint_supervision", "endpoint_anonymous", "profile_permutation"):
        for w in records(src):
            if w["arm"] == "joint":
                t = ix[w["group"], "joint"]
                assert all(t[k] == w[k] for k in t.keys() & w.keys())
    for (g, _), r in ix.items():
        assert r["n"] == {"all": 500, "novel": 42, "unseen": 111}[g]
        assert (
            r["n"] - r["failed"]
            >= min(r["panels"], r["stitches"])
            >= r["both"]
            >= r["profile"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_full"]
        )
        assert (
            r["oriented"]
            >= r["kind"]
            >= r["donor"]
            >= r["full"]
            >= r["exact_full"]
            >= 0
        )
        assert r["oriented"] >= r["lookup_full"] >= 0
        assert r["complete"] >= max(r["mode_named"], r["named"])
    pairs = records("profile_balance_pairs")
    cells = records("profile_balance_transitions")
    assert (
        len(pairs)
        == len({(p["group"], p["arm"], p["control"], p["metric"]) for p in pairs})
        == 9 * (len(rows[0]) - 3) + 9
    )

    def tally(r):
        return Counter(
            {
                "failed": r["failed"],
                "totals": r["n"] - r["failed"] - r["both"],
                "degree": r["both"] - r["profile"],
                "pass": r["profile"],
            }
        )

    for p in pairs:
        g, a, b, m = (p[k] for k in ("group", "arm", "control", "metric"))
        x = ix[g, a]
        other = x["lookup_full"] if b == "lookup" else ix[g, b][m]
        assert p["higher"] - p["lower"] == x[m] - other
        assert p["delta"] == round(1e6 * (x[m] - other) / x["n"])
        assert p["higher"] + p["lower"] <= x["n"]
        if m != "profile":
            continue
        before, after = Counter(), Counter()
        fixed = lost = 0
        for c in cells:
            if (c["group"], c["arm"], c["control"]) == (g, a, b):
                u, v, n = c["before"], c["after"], c["count"]
                before[u] += n
                after[v] += n
                fixed += n * int(u != "pass" and v == "pass")
                lost += n * int(v != "pass" and u == "pass")
        assert before == tally(ix[g, b]) and after == tally(x)
        assert (fixed, lost) == (p["higher"], p["lower"])
    r = ix["novel", "rare"]
    z = ix["all", "rare"]
    flags = {
        "profiles": int(
            r["profile"]
            >= 3 + max(ix["novel", k]["profile"] for k in ("joint", "permuted"))
        ),
        "graphs": int(r["incidence"] >= 10),
        "signed": int(r["oriented"] >= 8),
        "contours": int(r["exact"] >= 6),
        "retain": int(z["oriented"] >= 318 and z["full"] >= 115 and not z["failed"]),
    }
    assert records("profile_balance_gate") == [
        {**flags, "draw": int(all(flags.values()))}
    ]
