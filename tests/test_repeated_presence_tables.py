from tests.test_degree_forest_tables import records


def test_presence_accounting():
    rows = records("repeated_presence_scores")
    ns = {"all": 500, "unseen": 111, "novel": 42, "missing": 26}
    t = {(r["group"], r["method"]): r for r in rows}
    assert len(t) == len(rows) == 16
    for old in records("band_totals_scores"):
        if old["method"] == "height" and old["group"] in ns:
            same = t[old["group"], "height"]
            assert all(same[k] == old[k] for k in old.keys() & same.keys())
    bins = records("repeated_presence_blocks")
    assert len(bins) == 48
    for (g, k), r in t.items():
        assert r["n"] == ns[g]
        assert (
            r["n"]
            >= r["valid"]
            >= r["both"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["valid"] >= r["complete"] >= r["named"]
        assert (
            r["reference_panel"] + r["extras"] == r["pred_panel"] + r["missing_panels"]
        )
        assert (
            r["missing_panels"]
            == r["single"] + r["partial"] + r["co_absent"] + r["absent_slots"]
        )
        assert r["ref_split"] == t[g, "height"]["ref_split"]
        b = [v for v in bins if (v["group"], v["method"]) == (g, k)]
        assert sorted(v["size_min"] for v in b) == [2, 3, 5]
        for src, dst in [
            ("events", "blocks"),
            ("panels", "co_absent"),
            ("positive", "positive"),
        ]:
            assert sum(v[src] for v in b) == r[dst]
        assert all(
            v["panels"] >= v["size_min"] * v["events"]
            and 0 <= v["positive"] <= v["events"]
            for v in b
        )
    pairs = records("repeated_presence_pairs")
    assert len(pairs) == 120
    for z in pairs:
        g, m, k = z["group"], z["metric"], z["control"]
        assert z["sum"] == t[g, "whole"][m] - t[g, k][m]
        assert z["higher"] + z["lower"] <= ns[g]
        if m in {"roster", "both", "incidence", "oriented", "exact", "named"}:
            assert z["higher"] - z["lower"] == z["sum"]
    q = t["novel", "whole"]["incidence"]
    check = {
        "novel": int(
            q >= t["novel", "height"]["incidence"] + 2
            and q > t["novel", "permuted"]["incidence"]
        )
    }
    for m in ("oriented", "named"):
        check[m] = int(t["all", "whole"][m] >= t["all", "height"][m])
    assert records("repeated_presence_gate") == [
        {**check, "advance": int(all(check.values()))}
    ]


def test_rank_denominators():
    base = {
        r["group"]: r
        for r in records("repeated_presence_scores")
        if r["method"] == "height"
    }
    rows = records("repeated_presence_ranks")
    assert len(rows) == 16
    for g, s in base.items():
        sub = [r for r in rows if r["group"] == g]
        assert {r["method"] for r in sub} == {
            "all_slots",
            "panels",
            "shift_all_slots",
            "shift_panels",
        }
        for k in ("n", "cases", "events", "graph_ok", "candidates"):
            assert len({r[k] for r in sub}) == 1
        for r in sub:
            assert r["n"] == s["n"]
            assert (
                s["blocks"]
                == r["events"]
                >= r["top3"]
                >= r["top1"]
                >= r["graph_miss_top1"]
            )
            assert r["n"] >= r["cases"] >= r["all_in_three"]
            assert r["cases"] >= r["graph_ok"] + r["graph_miss_top1"]
            assert r["top1"] <= r["cases"] <= r["events"] <= r["rank_sum"]
