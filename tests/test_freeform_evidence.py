"""Check paper denominators and per-control identities against the data releases."""

import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def read(name, **match):
    with (REPORTS / (name + ".csv")).open(newline="", encoding="utf8") as f:
        return [
            x for x in csv.DictReader(f) if all(x[k] == v for k, v in match.items())
        ]


def one(name, **match):
    (row,) = read(name, **match)
    return row


def test_paired_endpoints_and_denominators():
    for k in ("geometry_raw", "program_predicted"):
        x = one("paired8_generation_scores", method=k, support="all")
        assert x["n"] == "500"
        assert int(x["matched"]) + int(x["missing"]) == int(x["n_gt"]) == 14266
        unseen = one("paired8_generation_scores", method=k, support="unseen")
        assert unseen["n"] == "111" and unseen["complete"] == "0"
    for k in ("geometry_raw", "program_emitted"):
        x = one("external_8b_transfer_scores", method=k, support="all")
        assert x["n"] == "112" and x["complete"] == "0"
    x = one("declaration_stages", support="total", limit="3", subset="all")
    assert x["seams"] == "14266" and x["spec"] == "664"
    y = one(
        "paired8_lookup_pairs",
        method="program_emitted",
        control="geometry_procedure",
        metric="verified",
        support="all",
    )
    assert y["higher"] == y["lower"] == "15"
    for m in ("geometry_procedure", "program_emitted"):
        assert one("paired8_lookup_scores", method=m)["verified"] == "76"


def test_reversal_strata():
    for metric in ("t2", "strict", "verified", "no_fallback_failure"):
        allrow = one("reversal_pairs", metric=metric, support="all")
        pieces = [
            r
            for r in read("reversal_pairs", metric=metric)
            if r["support"] not in ("all", "same")
        ]
        assert len(pieces) == 4
        for key in ("feedback", "uniform", "gain", "loss", "net", "n"):
            assert sum(int(x[key]) for x in pieces) == int(allrow[key])
    y = one("reversal_losses", failed="feedback", support="all")
    assert (int(y["n"]), int(y["fallback_only"])) == (85, 44)
    assert sum(int(y[k]) for k in ("matched_only", "both", "fallback_only")) == 85


def test_paired_sensitivity():
    results = {r["method"]: r for r in read("paired_fallback_scores")}
    assert len(results) == 6
    main = results["program_emitted"]
    for method, r in results.items():
        assert int(r["n"]) == 500
        assert int(r["sensitivity"]) == int(r["t2"]) + int(r["fallback_only"])
        assert (
            int(r["strict"])
            <= int(r["t2"])
            <= int(r["sensitivity"])
            <= 500 - int(r["rejected"])
        )
        if method == "program_emitted":
            continue
        for metric in ("t2", "strict", "sensitivity"):
            y = one(
                "paired_fallback_pairs", control=method, metric=metric, support="all"
            )
            assert (
                int(y["net"])
                == int(y["gain"]) - int(y["loss"])
                == int(main[metric]) - int(r[metric])
            )
            components = [
                z
                for z in read("paired_fallback_pairs", metric=metric, control=method)
                if z["support"] != "all"
            ]
            assert sum(int(z["n"]) for z in components) == 500
            for field in ("net", "gain", "loss"):
                assert sum(int(z[field]) for z in components) == int(y[field])


def test_edit_and_assembly():
    s = one("design_edit_scores", method="interval_main")
    assert (s["inputs"], s["verified"], s["behavior"]) == ("500", "115", "100")
    assert one("design_edit_scores", method="ease_count_main")["behavior"] == "96"
    for group, n in (("parent", "4"), ("edits", "16")):
        x = one("permission_assembly", group=group)
        assert x["end_hits"] == x["full"] == x["n"] == n
        assert x["converged"] == "0"
        assert one("transfer_permissions", kind=group, stage="dxf")["both"] == n


def test_fallback_stages_partition_the_same_drawings():
    for x in read("paired_fallback_scores"):
        rows = read("paired_fallback_capacity", method=x["method"])
        assert len(rows) == len({r["stage"] for r in rows}) == 9
        for k in ("n", "t2", "fallback_only", "sensitivity", "matched", "both"):
            assert sum(int(r[k]) for r in rows) == int(x[k])
        for stage in ("rejected", "complete"):
            (group,) = [r for r in rows if r["stage"] == stage]
            assert group["n"] == x[stage]
            assert group["fallback_only"] == "0"
        for r in rows:
            assert (
                int(r["t2"]) + int(r["fallback_only"])
                == int(r["sensitivity"])
                <= int(r["n"])
            )


def test_fixed_topology_and_mesh_direction():
    for level, expected in (
        ("incidence", (316, 316, 309)),
        ("oriented", (301, 255, 252)),
        ("exact", (177, 154, 152)),
    ):
        a, b = [
            one("replay_sewn_inventory", support="all", level=level, reference=t)
            for t in ("common", "full")
        ]
        assert a["after"] == b["before"]
        assert (int(a["before"]), int(b["before"]), int(b["after"])) == expected
    m = one("seam_mesh_change")
    assert [
        int(m[k])
        for k in ("n", "vertices", "triangles", "seams", "nodes", "changed", "ends")
    ] == [3, 13978, 25731, 8, 59, 56, 16]
    x = one("native_flip_audit", support="dispute", stage="matched")
    assert int(x["old_bad"]) + int(x["diff"]) - int(x["native_bad"]) == 2 * 7
    assert int(x["diff"]) == 7 + 5
    a = one("native_flip_audit", support="all", stage="matched")
    assert [int(a[k]) for k in ("seams", "diff", "omitted", "with_omitted")] == [
        14266,
        346,
        142,
        34,
    ]
    assert one("native_flip_coverage", support="all")["moved"] == "129"
