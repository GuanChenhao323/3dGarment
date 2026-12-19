from plot_material_stages import ROOT, figure

from tests.test_plan_evidence_tables import read


def test_cardinality_trace_and_totals():
    table = {x["method"]: x for x in read("mcount_scores")}
    assert len(table) == 4
    stages = read("mstage_lengths")
    for k, r in table.items():
        assert (
            r["n"],
            r["pred"],
            r["targets"],
            r["matched"],
            r["gathers"],
            r["complete"],
        ) == (500, 13992, 14266, 10158, 1262, 184)
        assert r["good"] == sum(r[s] for s in ("seam_equal", "ease", "gather"))
        assert r["donor"] <= r["hits"] <= min(r["proposed_matched"], r["gathers"])
        assert r["proposed_matched"] <= r["proposed"]
        if k in ("median", "declared"):
            for s in stages:
                if (
                    s["stage"] == "ideal"
                    and s["method"] == k
                    and s["support"] in ("all", "seam_equal", "ease", "gather")
                ):
                    field = "good" if s["support"] == "all" else s["support"]
                    assert r[field] == s["passed"]
            d = next(
                z
                for z in read("mstage_designs")
                if z["method"] == k and z["stage"] == "ideal"
            )
            assert r["full"] == d["full"]
    seq = [table[k]["expected_milli"] for k in ("median", "fixed", "count", "declared")]
    assert seq == sorted(seq)
    assert (
        table["fixed"]["proposed"]
        == table["count"]["proposed"]
        == table["median"]["proposed"]
    )
    assert table["fixed"]["hits"] == table["median"]["hits"] > table["count"]["hits"]
    assert table["fixed"]["gather"] < table["median"]["gather"]
    pairs = read("mcount_pairs")
    assert len(pairs) == 30
    for r in pairs:
        key = r["metric"] if r["metric"] != "sites" else "proposed"
        assert table[r["method"]][key] == r["gain"] + r["both"]
        assert table[r["control"]][key] == r["loss"] + r["both"]
        assert r["higher"] + r["lower"] <= r["changed"] <= r["n"]
        if key == "proposed" and r["method"] == "count" and r["control"] == "median":
            assert r["higher"] == r["lower"] == 0


def test_material_figure():
    assert (ROOT / "paper/material_stages.svg").read_bytes() == figure().encode()
