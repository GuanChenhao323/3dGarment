from tests.test_completed_tables import rows


def test_paired_prefix_pilot():
    data = rows("prefix_pilot_scores")
    t = {(r["method"], r["policy"]): r for r in data}
    assert len(t) == len(data) == 14
    diag = {r["method"]: r for r in rows("prefix_interventions")}
    assert set(diag) == {"geometry", "program"}
    for (m, p), r in t.items():
        arm = p.split("_")[0]
        assert (
            r["n"]
            == 8
            == r["ok"]
            + r["no_match"]
            + r["solver_failed"]
            + r["generation_rejected"]
            + r["relation_rejected"]
        )
        assert r["n_pred"] == r["matched"] + r["unmatched"]
        assert (
            r["n_gt"]
            == r["matched"] + r["missing"]
            == t["free", "geometry_raw"]["n_gt"]
        )
        assert r["strict"] <= r["complete"] and r["strict"] <= r["t2"] <= r["ok"]
        assert r["cd_n"] == r["ok"] + r["no_match"]
        raw = t[m, arm + "_raw"]
        for k in (
            "matched",
            "n_pred",
            "complete",
            "syntax",
            "tokens",
            "forced",
            "dead",
            "capped",
        ):
            assert r[k] == raw[k]
        if m == "prefix":
            d = diag[arm]
            assert r["syntax"] == d["accepted"] == 8 - r["dead"] - r["capped"]
            assert (
                r["changed"] <= r["forced"] == d["address"] + d["relation"] + d["other"]
            )
            assert r["n_pred"] <= d["stitches"]
            assert r["tokens"] <= 8 * 8192
    p = diag["program"]
    assert p["seam_equal"] + p["gather"] + p["ease"] == p["stitches"]
    assert p["has_directed"] <= p["accepted"]
