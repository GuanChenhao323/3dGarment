from tests.test_plan_evidence_tables import read


def indexed(name):
    rows = read(name)
    index = {(r["support"], r["method"]): r for r in rows}
    assert len(index) == len(rows)
    return index


def test_existing_controls_and_counts():
    records = indexed("rebalance_scores")
    rosters = indexed("rebalance_rosters")
    assert len(records) == 21 and records.keys() == rosters.keys()
    for table, old in [
        (records, indexed("seamgate_scores")),
        (rosters, indexed("seamgate_rosters")),
    ]:
        for (g, k), r in table.items():
            if k.startswith("base_"):
                assert r == old[g, k]
    for key, r in records.items():
        n = {"all": 500, "unseen": 111, "novel": 42}[r["support"]]
        assert n == r["n"]
        assert r["valid"] <= n
        assert r["incidence"] <= r["both"] <= min(r["panels"], r["stitches"])
        assert r["exact"] <= r["oriented"] <= r["incidence"]
        assert r["full"] <= r["donor"] <= r["kind"] <= r["oriented"]
        z = rosters[key]
        assert z["n"] == n and z["failed"] == n - r["valid"]
        assert z["final"] == z["local"] + z["fixed_set"] - z["lost_set"]
        assert z["after_missing"] == z["missing"] + z["dropped"] - z["restored"]
        assert z["after_extra"] == z["extra"] + z["inserted"] - z["removed"]
        assert (
            n - r["incidence"]
            == z["wrong_graph_wrong_names"] + z["wrong_graph_right_names"]
        )


def test_paired_net():
    records = indexed("rebalance_scores")
    effects = read("rebalance_effects")
    assert (
        len(effects)
        == len(
            {(z["support"], z["method"], z["control"], z["metric"]) for z in effects}
        )
        == 3 * 6 * 8
    )
    for z in effects:
        g, k = z["support"], z["metric"]
        n = z["n"]
        a, b = records[g, z["method"]][k], records[g, z["control"]][k]
        assert a - b == z["gain"] - z["loss"]
        assert z["gain"] <= min(a, n - b)
        assert z["loss"] <= min(b, n - a)
        assert abs(z["delta_ppm"] - (a - b) * 1e6 / n) <= 0.500001


def test_exposure_cells():
    seen = set()
    rows = read("rebalance_exposure")
    for row in rows:
        key = row["support"], row["cell"]
        assert key not in seen
        seen.add(key)
        assert 0 < row["designs"] <= row["n"]
        for k in ("typed", "placebo"):
            fixed, lost = row[k + "_fixed"], row[k + "_lost"]
            assert row["base_typed"] + fixed - lost == row[k]
            assert fixed <= min(row[k], row["n"] - row["base_typed"])
            assert lost <= min(row["base_typed"], row["n"] - row[k])
            if row["cell"].endswith(("_outside", "_unseen")):
                assert row[k] == row["base_typed"] == 0
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        part = [r for r in rows if r["support"] == g]
        assert (
            sum(r["n"] for r in part if not r["cell"].endswith("_outside")) == 277 * n
        )
        assert (
            sum(r["n"] for r in part if r["cell"].startswith("panel_present_"))
            == indexed("rebalance_rosters")[g, "typed"]["target"]
        )


def test_set_transitions():
    data = read("rebalance_transitions")
    scores = indexed("rebalance_scores")
    rosters = indexed("rebalance_rosters")
    for tag in ("all", "unseen", "novel"):
        part = [x for x in data if x["support"] == tag]
        assert (
            len(part) == 4
            and len({(x["original_set"], x["balanced_set"]) for x in part}) == 4
        )
        for k, col, prefix in (
            ("typed", "balanced_set", "new"),
            ("base_typed", "original_set", "old"),
        ):
            assert sum(x["n"] for x in part if x[col]) == rosters[tag, k]["final"]
            assert sum(x["n"] for x in part) == scores[tag, k]["n"]
            for a, b in (
                ("both_counts", "both"),
                ("graph", "incidence"),
                ("full", "full"),
            ):
                assert sum(x[prefix + "_" + a] for x in part) == scores[tag, k][b]
        for x in part:
            assert x["new_graph"] - x["old_graph"] == x["gained"] - x["lost"]
            assert x["gained"] + x["lost"] <= x["n"]
