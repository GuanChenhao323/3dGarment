"""Check paired contrasts and the link between signed diagnostics and official grades."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_pair_differences():
    scores = {(x["support"], x["method"]): x for x in read("witness_scores")}
    assert len(scores) == 9
    assert scores["novel", "witness"]["unsupported"] == "2"
    assert scores["novel", "joint"]["complete"] == "0"
    for g in ("novel", "familiar"):
        assert (
            scores[g, "direct"]["complete"]
            == scores[g, "declared"]["complete"]
            == scores[g, "declared"]["full_rule"]
        )
        assert scores[g, "direct"]["exact"] == scores[g, "shift"]["exact"] == "42"
    for r in read("witness_pairs"):
        group = r["support"]
        a, b = [
            scores[(k, "direct") if group == "matched" else (group, k)]
            for k in (r["method"], r["vs"])
        ]
        field = r["metric"]
        assert a["n"] == b["n"] == "42"
        delta = int(a[field]) - int(b[field])
        if field.endswith("_ppm"):
            assert abs(delta * 42 - int(r["sum_diff"])) <= 42
        else:
            assert delta == int(r["sum_diff"]) == int(r["higher"]) - int(r["lower"])


def test_assignment_and_minimum_counts():
    scores = {(x["support"], x["method"]): x for x in read("witness_scores")}
    maps = read("witness_maps")
    minima = read("witness_minimum")
    assert len(minima) == len(maps) == 15
    for a, b in zip(maps, minima, strict=True):
        assert all(a[k] == b[k] for k in ("support", "method", "subset", "n"))
        total = int(a["n"])
        assert (
            sum(int(a[k]) for k in ("panel", "edge", "tied", "limited", "complete"))
            == total
        )
        assert (
            int(a["common"])
            <= int(a["required"])
            <= min(int(a["program"]), int(a["endpoint"]))
        )
        assert a["needs_ease"] == a["blocked_ease"]
        assert (
            int(b["ease"])
            <= int(b["family"])
            <= int(b["direction"])
            <= int(b["program"])
            <= int(b["required"])
            <= int(b["common"])
            <= int(b["targets"])
        )
        for key in (
            "family",
            "direction",
            "program",
            "endpoint",
            "finish",
            "required",
            "common",
        ):
            assert int(b[key]) >= total - int(a[key])
        if a["subset"] == "all":
            s = scores[a["support"], a["method"]]
            assert a["n"] == s["valid"]
            assert total + int(a["failures"]) == 42
            assert all(a[k] == s[k] for k in ("complete", "verified", "joint"))
            for table, row in ((maps, a), (minima, b)):
                parts = [
                    q
                    for q in table
                    if q["support"] == a["support"]
                    and q["method"] == a["method"]
                    and q["subset"] != "all"
                ]
                assert len(parts) == 2
                for k in row.keys() - {"method", "support", "subset", "failures"}:
                    assert sum(int(p[k]) for p in parts) == int(row[k])


def test_vocabulary_replay_and_fixed_starting_geometry():
    (study,) = read("witness_design")
    assert study["pairs"] == "42" and study["same_actions"] == "40"
    scores = {(r["support"], r["method"]): r for r in read("witness_scores")}
    for tag in ("novel", "familiar"):
        pre = []
        for name in ("direct", "declared"):
            s = scores[tag, name]
            assert int(s["valid"]) == int(s["n"]) == 42
            pre.append(int(s["over"]) + int(s["fixed"]) - int(s["harmed"]))
        assert pre[0] == pre[1]
    for metric in ("complete", "verified", "joint"):
        (r,) = [
            r
            for r in read("witness_pairs")
            if r["method"] == "witness" and r["metric"] == metric
        ]
        assert int(r["higher"]) == int(r["lower"]) == 0


def test_manuscript_anchors():
    gen = {
        (r["method"], r["metric"]): r
        for r in read("paired8_generation_contrasts")
        if r["support"] == "all" and r["control"] == "geometry_raw"
    }
    assert [
        int(gen["program_predicted", m]["ppm"])
        for m in ("t2", "strict", "f1_ppm", "iou_ppm")
    ] == [56000, 28000, -23819, -10993]
    rows = {r["method"]: r for r in read("paired8_lookup_scores")}
    assert [
        int(rows[k]["verified"])
        for k in ("geometry_procedure", "program_emitted", "program_equal")
    ] == [76, 76, 59]
    assert [
        int(rows["program_emitted"][k]) for k in ("t2", "repair", "harm", "correct")
    ] == [108, 332, 140, 6557]
    assert rows["geometry_procedure"]["t2"] == "109"
    assert [
        (r["n"], r["program"], r["lookup"])
        for r in read("paired8_eligibility")
        if r["support"] in {"pass", "fail"}
    ] == [("161", "60", "60"), ("339", "48", "49")]


def test_closure_control_reproduces_signed_limits():
    for tag in ("novel", "familiar"):
        (base,) = [
            r
            for r in read("witness_minimum")
            if r["support"] == tag and r["method"] == "direct" and r["subset"] == "all"
        ]
        (maps,) = [
            r
            for r in read("witness_maps")
            if r["support"] == tag and r["method"] == "direct" and r["subset"] == "all"
        ]
        arms = {r["method"]: r for r in read("witness_closure") if r["support"] == tag}
        assert set(arms) == {"predicted", "equal", "declared", "gather", "permuted"}
        p = arms["predicted"]
        assert p["minimum"] == base["endpoint"] and p["unblocked"] == maps["endpoint"]
        for z in arms.values():
            assert z["n"] == "42" and z["n_seams"] == base["targets"]
            assert (
                0
                <= int(z["minimum"])
                <= int(z["fixed"])
                <= int(z["over"])
                <= int(z["n_seams"])
            )
            for k in ("cut", "unblocked"):
                assert int(z[k]) - int(p[k]) == int(z[k + "_higher"]) - int(
                    z[k + "_lower"]
                )
