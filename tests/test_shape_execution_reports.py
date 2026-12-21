"""Check the shape screen and cross-scoring against independently published totals."""

from experiments.structure import grade_related_shapes as shapes
from experiments.structure import placement_execution as labels
from tests.test_plan_evidence_tables import read


def test_related_shapes():
    s = {(r["support"], r["method"]): r for r in read("related_shapes")}
    assert len(s) == 20
    assert read("related_shape_gate") == [shapes.decision(s)]
    for (tag, m), r in s.items():
        assert r["n"] == shapes.GROUPS[tag]
        assert (
            0
            <= r["clean"]
            <= r["feasible"]
            <= r["full"]
            <= r["complete"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["t1_fail"] <= r["valid"]
        if m == "direct":
            assert r["changed"] == r["vertices"] == r["motion_um"] == 0
        else:
            assert r["changed"] <= r["pairs"]
            assert r["changed"] == s[tag, "joint"]["changed"]
    for x in read("placement_scores"):
        if x["method"] != "direct" or x["support"] not in shapes.GROUPS:
            continue
        z = s[x["support"], "direct"]
        if x["rule"] == "program":
            assert x["full_rule"] == z["full"]
        if x["rule"] == "raw":
            for k in (
                "n",
                "valid",
                "complete",
                "matched",
                "iou_ppm",
                "f1_ppm",
                "t1_fail",
            ):
                assert x[k] == z[k]
    pairs = read("related_shape_pairs")
    assert len(pairs) == 175
    for x in pairs:
        k, t = x["metric"], x["support"]
        a, b = s[t, x["method"]], s[t, x["baseline"]]
        assert x["rise"] + x["fall"] <= a["changed"]
        check_delta(a, b, x, k)
    (links,) = read("related_shape_coverage")
    assert links["links"] == sum(links[k] for k in ("chosen", "taken", "far", "sparse"))
    assert links["free_back"] == 5
    causes = read("related_shape_failures")
    assert len(causes) == 4
    for x in causes:
        assert sum(v for k, v in x.items() if k not in ("method", "n")) == 10 == x["n"]
        assert x["feasible"] == s["unmatched", x["method"]]["feasible"]
        assert (
            x["feasible"] + x["motion"] + x["instruction"]
            == s["unmatched", x["method"]]["complete"]
        )


def check_delta(a, b, x, k):
    if k.endswith("_ppm"):
        assert abs(a[k] - b[k] - x["delta_ppm"]) <= 1
    else:
        assert a[k] - b[k] == x["rise"] - x["fall"]
        assert round((a[k] - b[k]) * 1e6 / a["n"]) == x["delta_ppm"]


def test_placement_execution():
    s = {
        (r["support"], r["selector"], r["geometry"], r["label"]): r
        for r in read("placement_execution")
    }
    assert len(s) == 180

    def unchanged(a, b):
        assert all(
            a[k] == b[k]
            for k in (
                "n",
                "self_pass",
                "verified",
                "full_rule",
                "joint",
                "t2",
                "iou_ppm",
                "f1_ppm",
            )
        )

    for r in read("placement_scores"):
        t, m, k = r["support"], r["method"], r["rule"]
        if t in ("all", "unseen", "novel") and m in labels.HEADS:
            unchanged(r, s[t, m, k, "equal" if k == "raw" else k])
    for r in read("placement_cross"):
        t, m, k = r["support"], r["selector"], r["rule"]
        if t in ("all", "unseen", "novel") and m in labels.RULES:
            unchanged(r, s[t, m, k, k])
    for (t, m, g, l), r in s.items():
        assert 0 <= r["joint"] <= min(r["self_pass"], r["verified"], r["full_rule"])
        assert r["full_rule"] == s[t, m, l, l]["full_rule"]
        for k in ("verified", "t2", "iou_ppm", "f1_ppm"):
            assert r[k] == s[t, m, g, "program"][k]
        assert (
            sum(r[k] for k in ("fail_equal", "fail_ease", "fail_gather"))
            >= r["n"] - r["self_pass"]
        )
    pairs = read("placement_execution_pairs")
    assert len(pairs) == 630 and [labels.decision(pairs)] == read(
        "placement_execution_gate"
    )
    for x in pairs:
        t, m, k = x["support"], x["selector"], x["metric"]
        a, b = (
            s[t, m, x["geometry"], x["label"]],
            s[t, m, x["other_geometry"], x["other_label"]],
        )
        check_delta(a, b, x, k)
        assert x["positive"] + x["negative"] <= x["groups"]
        if not k.endswith("_ppm"):
            assert x["leave_min"] == a[k] - b[k] - x["max_gain"]
    changes = read("placement_attribution")
    assert len(changes) == 15
    for x in changes:
        t, m = x["support"], x["selector"]
        a = s[t, m, "program", "program"]["joint"]
        b = s[t, m, "mode", "mode"]["joint"]
        c = s[t, m, "mode", "program"]["joint"]
        assert x["gain"] - x["loss"] == a - b
        assert x["execution_gain"] - x["execution_loss"] == a - c
        assert x["gain"] == sum(
            x[k] for k in ("attach_only", "verification", "residual", "both")
        )


def test_execution_chart():
    from experiments.structure.plot_shape_execution import ROOT, figure

    assert (ROOT / "paper" / "shape_execution.svg").read_text(
        encoding="utf8"
    ) == figure()
