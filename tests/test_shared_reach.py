from shared_reach import tables

from tests.test_plan_evidence_tables import read


def test_first_failure_partition():
    base = dict.fromkeys(("endpoint", "feasible", "union", "conflict"), 0)
    rows = [
        {
            "graph": {"support": "incomplete"},
            "adaptive": {
                "support": "unique_miss",
                "scores": {"endpoint": 1, "blocked_gather": 2},
            },
        },
        {
            "graph": {"support": "shared_miss", "scores": {**base, "direction": 1}},
            "adaptive": {
                "support": "shared_pass",
                "scores": {**base, "feasible": 1, "union": 1},
            },
        },
    ]
    rep = tables(rows)
    pair = next(
        r
        for r in rep["sreach_pairs.csv"]
        if r["metric"] == "union" and r["support"] == "shared"
    )
    assert pair["adaptive_only"] == pair["n"] == 1
    assert all(
        r["n"] == 0 for r in rep["sreach_pairs.csv"] if r["support"] == "both_miss"
    )
    arm = next(
        r
        for r in rep["sreach_counts.csv"]
        if r["support"] == "unique_miss" and r["method"] == "adaptive"
    )
    assert arm["n"] == arm["endpoint"] == 1
    assert arm["blocked_gather"] == 2


def test_reach_receipts():
    counts = read("sreach_counts")
    main = {r["method"]: r for r in read("orbit_scores") if r["support"] == "all"}
    assert len(counts) == 10
    for m in ("adaptive", "graph"):
        group = [r for r in counts if r["method"] == m]
        viable = [r for r in group if r["support"] != "incomplete"]
        assert sum(x["n"] for x in group) == main[m]["n"] == 500
        for k, field in (("n", "complete"), ("verified", "verified")):
            assert sum(x[k] for x in viable) == main[m][field]
        assert sum(x["n"] for x in viable if x["support"] == "shared_miss") == 67
        for r in viable:
            assert r["n"] == sum(
                r[k] for k in ("endpoint", "direction", "coupled", "feasible")
            )
            assert (
                r["feasible"]
                == r["cut_at_ten"] + r["clean_at_ten"]
                == r["union"] + r["conflict"]
            )
            assert r["union_clean"] <= r["union"]
            assert (
                r["endpoint"]
                <= r["blocked_plain"] + r["blocked_gather"] + r["blocked_ease"]
            )
            if r["support"].endswith("_pass"):
                assert r["n"] == r["feasible"]
                assert r["own"] <= r["union"]
            else:
                assert r["verified"] == 0
    pairs = read("sreach_pairs")
    assert len(pairs) == 10
    misses = next(
        p for p in pairs if p["metric"] == "miss" and p["support"] == "shared"
    )
    for p in pairs:
        assert p["n"] == sum(
            p[k] for k in ("both", "neither", "graph_only", "adaptive_only")
        )
        if p["support"] == "both_miss":
            assert p["n"] == misses["both"]
        else:
            assert p["n"] == 186
            for m in ("adaptive", "graph"):
                k = p["metric"]
                target = (
                    67
                    if k == "miss"
                    else sum(
                        r[k]
                        for r in counts
                        if r["method"] == m and r["support"].startswith("shared_")
                    )
                )
                assert p["both"] + p[m + "_only"] == target
