"""Check paired accounting using aggregate data alone."""

from tests.test_completed_tables import rows, table


def test_lookup():
    common = table("common_start", 48)
    lookup = table("action_lookup", 36)
    for (tag, m, _), r in lookup.items():
        post = lookup[tag, "post", ""]
        separate = lookup[tag, "separate", ""]
        if m in ("post", "separate", "measured"):
            assert all(
                common[tag, m, ""][k] == v
                for k, v in r.items()
                if k in common[tag, m, ""]
            )
        assert r["valid"] + r["generation_rejected"] == r["n"]
        assert all(
            r[k] == post[k]
            for k in ("complete", "matched", "critical", "run_matched", "eligible")
        )
        assert r["critical"] >= r["run_matched"] >= max(r["roles"], r["solved"])
        assert r["all_solved"] <= r["eligible"]
        assert r["retained"] + r["lost_gain"] == separate["gain"]
        assert r["retained"] + r["new_gain"] == r["gain"]
        assert r["disagree"] >= r["amount_only"] >= 0
        if m == "post":
            assert r["amount_only"] == 0
        assert r["verified"] <= r["strict"] <= r["t2"]
    for r in rows("action_lookup_pairs"):
        a, b = (lookup[r["support"], m, ""] for m in (r["method"], r["control"]))
        assert r["higher"] + r["lower"] + r["tied"] == r["n"]
        k = r["metric"]
        if k in ("t2", "verified", "exact_verified", "strict", "complete", "t1_fail"):
            assert r["higher"] - r["lower"] == a[k] - b[k]


def test_support():
    s = {r["subset"]: r for r in rows("action_lookup_support")}
    z = table("action_lookup", 36)["total", "separate", ""]
    assert s["all"]["drawn"] == z["valid"]
    assert s["conflict"]["designs"] == z["eligible"]
    assert s["gain"]["designs"] == z["gain"]
    for r in s.values():
        assert r["designs"] >= r["drawn"] >= r["exact_hit"]
        assert r["graph_max"] + r["graph_distinct"] <= r["designs"] + 1
        assert r["stream_max"] + r["stream_distinct"] <= r["drawn"] + 1
        assert r["local_hit"] <= r["seams"]


def test_amounts():
    lookup = table("action_lookup", 36)
    counts = table("action_lookup_amounts", 72)
    for (tag, m, k), r in counts.items():
        base = counts[tag, "post", k]
        assert all(
            r[j] == base[j]
            for j in ("reference", "matched", "present", "complete", "conflict")
        )
        assert r["reference"] >= r["matched"] >= r["role"] >= r["directed_pass"]
        assert r["role"] >= r["within"] >= 0
        assert r["matched"] >= r["passed"] >= r["directed_pass"]
        assert r["present"] >= r["complete"] >= r["verified"] + r["complete_with_miss"]
        assert (
            sum(counts[tag, m, x]["conflict"] for x in ("modal", "variable"))
            == lookup[tag, m, ""]["critical"]
        )
