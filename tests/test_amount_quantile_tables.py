"""Validate the development denominators, matched losses and blind/list distinction."""

from tests.test_completed_tables import rows


def table(name, *keys):
    data = rows("amount_quantiles_" + name)
    index = {tuple(v[k] for k in keys): v for v in data}
    assert len(index) == len(data)
    return index


def test_coverage_and_component_accounting():
    a = table("coverage", "support", "method")
    d = table("decomposition", "support", "method")
    for tag, seams, correct in (("pinned", 648, 480), ("invariant", 257, 195)):
        for name in ("median", "window1", "quantiles", "window5", "grid"):
            v = a[tag, name]
            assert v["seams"] == seams and v["correct"] == correct
            assert v["complete"] <= v["designs"]
            assert (
                v["hits"]
                == a[tag, v["control"]]["hits"] + v["gain"] - v["loss"]
                <= correct
            )
        assert a[tag, "grid"]["hits"] == correct
        for name in ("learned", "aligned1", "aligned3", "aligned7", "aligned9"):
            v = d[tag, name]
            assert v["wrong_role"] + correct == seams == v["seams"]
            assert (
                sum(v[k] for k in ("hit", "cancel", "amount", "solver", "sum", "both"))
                == correct
            )
            assert 0 <= v["passed"] - v["hit"] - v["cancel"] <= v["wrong_role"]
            assert v["hit"] <= min(v["amount_in"], v["own_in"]) <= correct
            assert v["passed"] <= d[tag, "any"]["passed"]


def test_reordering():
    a = table("coverage", "support", "method")
    c = table("coupling", "support", "method")
    assert len(c) == 12
    for (tag, m), v in c.items():
        parent = m.split("_")[0]
        assert v["local"] == c[tag, parent + "_aligned"]["local"]
        assert v["whole"] <= v["local"] <= v["seams"]
        assert v["full"] <= v["possible"] <= v["designs"]
        assert v["full"] == c[tag, "quantiles_aligned"]["full"] + v["gain"] - v["loss"]
        assert (
            max(v[f"slot_{j}"] for j in range(5))
            <= v["full"]
            <= sum(v[f"slot_{j}"] for j in range(5))
        )
        if tag != "complete":
            z = a[tag, "window5" if parent == "windows" else "quantiles"]
            assert v["local"] == z["hits"] and v["possible"] == z["complete"]
            if parent == "quantiles":
                assert v["slot_2"] == a[tag, "median"]["complete"]


def test_paired_arms():
    s = table("scores", "support", "method")
    g = table("ceilings", "support", "method")
    old = {(r["support"], r["method"]): r for r in rows("garment_modes_scores")}
    assert len(s) == 88 and len(g) == 16
    for (tag, m), v in s.items():
        assert v["n"] == sum(
            v[k]
            for k in (
                "valid",
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
            )
        )
        assert v["exact_verified"] <= v["verified"] <= v["strict"] <= v["t2"]
        assert v["strict"] <= v["complete"] <= v["valid"]
        if m == "learned":
            for k, t in old[tag, m].items():
                assert v[k] == t
        if tag == "all":
            assert v["n"] == 388 and v["generation_rejected"] >= 17
            for k in (
                "n",
                "valid",
                "over",
                "matched",
                "complete",
                "t2",
                "verified",
                "exact_verified",
            ):
                assert (
                    sum(s[x, m][k] for x in ("none", "modal", "other"))
                    == v[k]
                    == sum(s[x, m][k] for x in ("seen", "unseen"))
                )
        for group in ("aligned", "shuffled"):
            if m == "learned" or m.startswith(group):
                assert all(
                    v[k] <= g[tag, group][k]
                    for k in ("verified", "t2", "strict", "exact_verified")
                )
    for r in rows("amount_quantiles_paired"):
        x, y = [s[r["support"], r[k]] for k in ("method", "control")]
        assert x["n"] == r["n"] == r["higher"] + r["lower"] + r["tied"]
        key = r["metric"]
        if not key.endswith("_ppm"):
            assert x[key] - y[key] == r["higher"] - r["lower"]


def test_cross_stage_consistency():
    t = table("trace", "method")
    limits = table("limits", "method", "stage")
    c = table("coupling", "support", "method")
    d = table("decomposition", "support", "method")
    z = table("invariant", "method")
    assert len(t) == 11 and len(z) == 13 and len(limits) == 20
    for (m,), v in t.items():
        assert v["role"] == 480 and v["seams"] == 648 and v["designs"] == 154
        for a, b in (("request", "closed"), ("closed", "projected")):
            assert v[a] + v[b + "_gain"] - v[b + "_loss"] == v[b]
        if ("pinned", m) in d:
            assert d["pinned", m]["passed"] == v["projected"]
    for group in ("aligned", "shuffled"):
        a = c["pinned", "quantiles_" + group]
        y = limits[group + "_list", "request"]
        assert (y["whole"], y["local"], y["whole_complete"], y["local_complete"]) == (
            a["whole"],
            a["local"],
            a["full"],
            a["possible"],
        )
        for stage in ("request", "closed", "projected", "invariant_projected"):
            v = limits[group + "_list", stage]
            assert v["whole"] <= v["local"] <= v["seams"]
            assert v["whole_complete"] <= v["local_complete"] <= v["designs"]
            for m in ("learned", group):
                h = limits[m, stage]
                assert h["whole"] == h["local"] <= v["whole"]
                if stage != "invariant_projected":
                    assert h["whole"] == t[m,][stage]
                else:
                    assert z[m,]["clean"] <= h["whole_complete"]
        for k, tag in (("projected", "pinned"), ("invariant_projected", "invariant")):
            assert d[tag, "any"]["passed"] == limits["aligned_list", k]["local"]


def test_figure():
    from scripts.plot_amount_quantiles import ROOT, figure

    assert (ROOT / "paper/amount_quantiles.svg").read_bytes() == figure().encode()
