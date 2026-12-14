from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_published_plot():
    from scripts.plot_gather_bands import ROOT, figure

    assert (ROOT / "paper/gather_bands_first.svg").read_text(encoding="utf8") == figure()


def test_primary_denominators():
    z = index("exhausted_prefix_first", "support", "arm", "method")
    assert len(z) == 18
    for (s, a, m), v in z.items():
        assert v["finished"] + v["dead"] + v["limited"] == v["n"]
        assert (
            v["header_high"]
            + v["header_low"]
            + v["header_correct"]
            + v["header_missing"]
            == v["n"]
        )
        assert v["matched"] + v["missing"] == v["n_gt"]
        assert v["matched"] + v["unmatched"] == v["n_pred"]
        assert v["valid"] + v["rejected"] == v["n"]
        assert v["strict"] <= v["complete"] <= v["can_stop"] <= v["valid"]
        assert v["complete"] == v["blocked"] + v["witness"] + v["unknown"]
        if s == "all":
            assert v["n"] == 8
            for k, x in v.items():
                if type(x) is int and not k.endswith("_ppm"):
                    assert x == z["exhausted", a, m][k] + z["other", a, m][k]
        if s == "other":
            assert all(
                x == z[s, a, "original"][k] for k, x in v.items() if type(x) is int
            )
    for r in rows("exhausted_prefix_first_pairs"):
        t, a, k = r["support"], r["arm"], r["metric"]
        x = z[t, a, r["method"]][k] - z[t, a, r["control"]][k]
        assert r["increase"] + r["decrease"] <= r["n"]
        if k == "f1_ppm":
            assert abs(r["total"] - x * r["n"]) <= r["n"]
        else:
            assert r["total"] == x
            if k != "matched":
                assert x == r["increase"] - r["decrease"]


def test_grid_replay():
    summary = index("gather_bands_first", "arm")
    replay = index("gather_witness_first", "arm")
    z = index("exhausted_prefix_first", "support", "arm", "method")
    for (a,), v in summary.items():
        group = [r for r in rows("gather_bands_first_grid") if r["arm"] == a]
        assert len(group) == 39
        w = replay[a,]
        assert w["eligible"] == v["n"] <= z["all", a, "original"]["complete"]
        assert v["total"] == w["n"] == 8
        for k in ("free", "semantic", "reference"):
            assert v[k + "_excluded"] == w[k]
        assert w["witness_bins"] == sum(r["witness"] for r in group)
        assert w["excluded_bins"] == sum(r["excluded"] for r in group)
        for i, r in enumerate(group, 22):
            assert r["low_milli"] == 50 * i and r["high_milli"] == (
                50 * i + 50 if i < 60 else 0
            )
            assert r["witness"] + r["excluded"] <= v["n"]
            assert r["semantic_witness"] <= r["witness"]
        assert v["three"] <= v["side"] <= v["kind"] <= v["gathers"]
        if w.get("own", 0):
            assert w["motion_um"] <= 10000 * w["own"]
            assert w["own_worst_um"] <= 3000 * w["own"]
