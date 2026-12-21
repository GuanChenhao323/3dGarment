from tests.test_plan_evidence_tables import read


def test_sealed_source_breakdown():
    results = {
        (r["scope"], r["selector"], r["execute"]): r
        for r in read("panel_source_scores")
    }
    s29 = {
        (r["support"], r["rule"]): r
        for r in read("placement_scores")
        if r["method"] == "select"
    }
    for z in read("panel_source_search"):
        t, k = z["scope"], z["rule"]
        n = z["n"]
        assert n == sum(
            z[j] for j in ("accepted", "rejection", "none", "already", "exhausted")
        )
        assert z["tried"] == sum(
            z[j]
            for j in (
                "cut",
                "solver_failed",
                "residual",
                "accepted",
                "relation_rejected",
            )
        )
        assert z["truncated"] <= z["exhausted"]
        assert z["tried"] <= 8 * (z["exhausted"] + z["accepted"])
        a = results[t, "whole_" + k, k]
        b = results[t, "mix_" + k, k]
        for field in (
            "verified",
            "joint",
            "t2",
            "complete",
            "full_rule",
            "t1_fail",
            "iou_ppm",
            "f1_ppm",
        ):
            assert a[field] == s29[t, k][field]
        assert 0 <= b["joint"] - a["joint"] <= z["accepted"]
        assert b["t1_fail"] <= a["t1_fail"]
        assert b["self_pass"] >= a["self_pass"]
    for (t, sel, exe), r in results.items():
        raw = results[t, sel, "raw"]
        assert r["matched"] == raw["matched"] and r["complete"] == raw["complete"]
        assert raw["over"] == r["over"] + r["fixed"] - r["harmed"]
        assert r["joint"] <= min(r["verified"], r["full_rule"], r["self_pass"])
        assert r["peak_um"] <= 10000


def test_paired_differences():
    rows = {
        (r["selector"], r["execute"]): r
        for r in read("panel_source_scores")
        if r["scope"] == "all"
    }
    for x in read("panel_source_pairs"):
        k = x["metric"]
        a = rows[x["selector"], x["execute"]]
        b = rows[x["control"], x["execute"]]
        if k.endswith("_ppm"):
            assert abs(a[k] - b[k] - x["delta_ppm"]) <= 1
        else:
            assert x["increased"] - x["decreased"] == a[k] - b[k]
            assert x["delta_ppm"] == 2000 * (a[k] - b[k])
        assert x["groups"] == 325
    (g,) = read("panel_source_gate")
    assert g["gain"] == rows["mix_program", "program"]["joint"] - 86


def test_two_source_upper_bound():
    from experiments.structure.panel_source_limit import perfect, unordered

    kind = ("gather", True, 1.25, None)
    gold = ("gather", True, 1.25, 200)
    opposite = ("gather", False, 1.25, 200)
    assert unordered({"a": {0: kind}}, {"other": {3: gold}})
    assert not unordered({"a": {0: kind}}, {"other": {3: opposite}})
    assert not unordered(
        {"a": {0: kind, 1: kind}}, {"other": {3: gold}, "z": {0: gold}}
    )
    assert not perfect([1, 1], [1, 2], lambda a, b: a == b)
    bounds = {r["scope"]: r for r in read("panel_source_limit")}
    details = [r for r in read("panel_source_breakdown") if r["rule"] == "program"]
    for r in details:
        if not r["n"]:
            continue
        v = bounds[r["search"]]
        assert (
            v["n"]
            == r["n"]
            == sum(r[k] for k in ("unmatched", "commands", "geometry", "joint"))
        )
        assert v[r["stage"]] == r["geometry"] + r["joint"]
    for v in bounds.values():
        assert v["joint"] <= v["mix"] <= v["sources"] <= v["arbitrary"] <= v["n"]
    assert bounds["all"]["joint"] + bounds["truncated"]["sources"] < 91


def test_figure():
    from pathlib import Path
    from xml.etree import ElementTree

    from experiments.structure.plot_projection_gap import figure

    text = figure()
    assert ElementTree.fromstring(text).tag.endswith("svg")
    assert text == (
        Path(__file__).resolve().parents[1] / "paper/projection_gap.svg"
    ).read_text(encoding="utf8")
