from tests.test_degree_forest_tables import records


def test_independent_baselines():
    old = {r["method"]: r for r in records("paired8_lookup_scores")}
    rows = records("gather_neighbors")
    flags = {(v["group"], v["policy"], v["arm"]): v for v in rows}
    assert len(flags) == len(rows) == 36
    requests = records("gather_neighbor_requests")
    r = {(v["group"], v["policy"], v["arm"], v["pool"], v["kind"]): v for v in requests}
    assert len(r) == len(requests) == 288
    for (g, k, a), v in flags.items():
        base = flags[g, k, "base"]
        if g == "all" and a == "base":
            for m in old[k].keys() & v.keys():
                assert v[m] == old[k][m], m
        for m in (
            "complete",
            "full_rule",
            "n",
            "active",
            "eligible",
            "gathers",
            "matched",
            "generation_rejected",
            "targets",
        ):
            assert v[m] == base[m]
        assert v["n"] == {"all": 500, "unseen": 111, "novel": 42, "external_new": 14}[g]
        assert v["peak_um"] <= 10000
        assert v["n"] - v["generation_rejected"] >= v["active"] >= v["changed"]
        assert v["targets"] == v["command_gains"] + v["gather_bad"] <= v["gathers"]
        assert v["joint"] <= min(v["own"], v["full_rule"], v["verified"])
        assert v["joint"] <= base["joint"] + v["eligible"]
        assert v["t2"] >= v["strict"] >= v["verified"]
        assert v["solver_failed"] == 0
        assert v["over"] == base["over"] + v["broken"] - v["fixed"]
        assert v["outside"] >= v["drift"] >= 0
        if a != "open":
            assert not v["drift"]
        if a == "base":
            assert not any(
                v[m] for m in ("fixed", "broken", "changed", "command_gains")
            )
        for pool in ("target", "other"):
            t = r[g, k, a, pool, "all"]
            for m in ("support", "gain", "loss", "passed", "post"):
                assert t[m] == sum(
                    r[g, k, a, pool, j][m] for j in ("seam_equal", "ease", "gather")
                )
            assert t["support"] >= t["gain"] + t["passed"]
            assert t["post"] == t["passed"] - t["loss"] + t["gain"] >= t["gain"]
        assert r[g, k, a, "other", "all"]["loss"] == v["other_loss"]
        for col, m in (("gain", "fixed"), ("loss", "broken"), ("support", "matched")):
            assert (
                sum(r[g, k, a, pool, "all"][col] for pool in ("target", "other"))
                == v[m]
            )

    pairs = records("gather_neighbor_pairs")
    assert len(pairs) == 528
    for t in pairs:
        x = flags[t["group"], t["policy"], t["arm"]]
        y = flags[t["group"], t["control"], t["variant"]]
        m = t["metric"]
        col = m + "_sum" if m.endswith("_ppm") else m
        assert x[col] - y[col] == t["net"]
        assert t["n"] == t["higher"] + t["lower"] + t["tie"]
        if m in ("t2", "strict", "verified", "joint", "own", "t1_fail"):
            assert t["higher"] - t["lower"] == t["net"]

    a, b, c = [
        flags["all", "program_emitted", j] for j in ("protected", "base", "open")
    ]

    def holds(m, margin=0):
        return a[m] + margin >= max(b[m], c[m])

    d = {
        "joint": int(holds("joint", -1)),
        "retain": int(holds("verified") and holds("t2")),
        "failures": int(
            all(a[m] <= min(b[m], c[m]) for m in ("t1_fail", "solver_failed"))
        ),
        "fidelity": int(holds("iou_ppm_sum", 500000) and holds("f1_ppm_sum", 500000)),
    }
    d["advance"] = int(all(d.values()))
    d["protect"] = int(a["other_loss"] < c["other_loss"])
    d["lookup"] = int(
        all(
            a["joint"] > flags["all", j, "protected"]["joint"]
            for j in ("geometry_procedure", "program_procedure")
        )
    )
    assert records("gather_neighbor_gate") == [d]
