from tests.test_degree_forest_tables import records


def test_anonymous_slots():
    t = {(v["group"], v["arm"]): v for v in records("profile_permutation")}
    flow = records("profile_permutation_steps")
    h = {(r["group"], r["arm"], r["partition"]): r for r in flow}
    assert len(t) == 12 and len(h) == len(flow) == 48
    for table in ("endpoint_supervision", "rank_transfer_limits"):
        for r in records(table):
            q = t[r["group"], r["arm"]]
            assert all(q[k] == r[k] for k in r.keys() & q.keys())
    for r in records("crossed_sets"):
        if r["arm"] == "jj" and (r["group"], "joint") in t:
            assert r["roster"] == t[r["group"], "joint"]["roster"]
    for (g, a), r in t.items():
        assert (
            r["n"]
            >= r["active"]
            >= r["positive"]
            >= r["profile"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["degree"] <= min(r["slots"], r["positive"])
        assert r["profile"] <= r["both"] <= min(r["panels"], r["stitches"])
        assert r["both"] - r["profile"] == r["higher"] + r["lower"] + r["tie"]
        first = h[g, a, "all"]
        assert [
            first[k]
            for k in (
                "panels",
                "stitches",
                "profile",
                "incidence",
                "oriented",
                "exact",
                "pass",
            )
        ] == [
            r["n"] - r["panels"],
            r["panels"] - r["both"],
            r["both"] - r["profile"],
            r["profile"] - r["incidence"],
            r["incidence"] - r["oriented"],
            r["oriented"] - r["exact"],
            r["exact"],
        ]
        sub = [h[g, a, k] for k in ("slots", "degree", "aligned")]
        assert [z["n"] for z in sub] == [
            r["n"] - r["slots"],
            r["slots"] - r["degree"],
            r["degree"],
        ]
        for z in sub:
            assert (
                sum(
                    z[k]
                    for k in (
                        "active",
                        "stitches",
                        "positive",
                        "isolated",
                        "incidence",
                        "oriented",
                        "exact",
                        "pass",
                    )
                )
                == z["n"]
            )
            assert z["same_positive"] == z["same_profile"] + z["isolated"]
        for k in (
            "positive",
            "profile",
            "incidence",
            "oriented",
            "exact",
            "isolated",
            "roster",
        ):
            assert sum(z["same_" + k] for z in sub) == r[k]
        assert r["target_seen"] == t[g, "joint"]["target_seen"]
