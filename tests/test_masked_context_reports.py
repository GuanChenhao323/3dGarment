from audit_masked_seams import ALL, METHODS, SUBSETS, ceilings

from tests.test_plan_evidence_tables import read


def test_selection_granularity():
    def hit(a, b):
        return {"hits": {k: [1, 1, int(a if k == "context" else b)] for k in ALL}}

    g = [
        {"complete": True, "matches": [hit(True, False), hit(False, True)]},
        {"complete": False, "matches": [hit(True, True)]},
    ]
    assert ceilings(g, 1)["whole"] == 1
    d = ceilings(g, 2)
    assert d["context"] == d["visible"] == d["whole"] == 0
    assert d["stitch"] == 1


def test_masked_partitions():
    rows = read("seam_context_roles")
    d = {(r["drawing"], r["group"], r["method"]): r for r in rows}
    assert len(rows) == len(d) == 2 * len(SUBSETS) * len(METHODS)
    for (arm, tag, k), r in d.items():
        assert 0 <= r["side"] <= r["kind"] <= r["matched"]
        if k == "threshold":
            assert r["correct"] == -1
        else:
            assert 0 <= r["correct"] <= r["side"]
        assert (
            d[arm, tag, "context"]["side"] - r["side"]
            == r["context_gain"] - r["context_loss"]
        )
        if tag == "all":
            for parts in (
                ("passing", "failing"),
                ("complete", "incomplete"),
                ("seam_equal", "ease", "gather"),
            ):
                for f in (
                    "matched",
                    "kind",
                    "side",
                    "correct",
                    "context_gain",
                    "context_loss",
                ):
                    if f == "correct" and k == "threshold":
                        continue
                    assert r[f] == sum(d[arm, t, k][f] for t in parts)


def test_masked_selection_ceiling():
    rows = read("seam_context_ceilings")
    assert len(rows) == 4
    for arm in ("geometry", "program"):
        a, b = (
            {r["level"]: r for r in rows if r["drawing"] == arm}[t]
            for t in ("role", "instruction")
        )
        for r in (a, b):
            assert r["n"] == 500 and r["targets"] == 14266
            assert r["matched"] + r["unmatched"] == r["generated"] == 12452
            assert (
                max(r["context"], r["visible"])
                <= r["whole"]
                <= r["stitch"]
                <= r["complete"]
                <= 500 - r["rejected"]
            )
        assert all(b[k] <= a[k] for k in (*ALL, "whole", "stitch"))
        if arm == "geometry":
            assert b["stitch"] - max(b["visible"], b["context"]) == 4


def test_masked_figure():
    from xml.etree import ElementTree

    from plot_masked_seams import ROOT, figure

    data = (ROOT / "paper" / "masked_seams.svg").read_bytes()
    assert data == figure().encode("utf8")
    assert ElementTree.fromstring(data).tag.endswith("svg")


def test_execution_against_reader_and_control_tables():
    summaries = read("masked_context_scores")
    s = {(r["drawing"], r["subset"], r["method"]): r for r in summaries}
    assert len(s) == len(summaries) == 48
    roles = {
        (r["drawing"], r["group"], r["method"]): r for r in read("seam_context_roles")
    }
    ceilings = {
        r["drawing"]: r
        for r in read("seam_context_ceilings")
        if r["level"] == "instruction"
    }
    controls = {(r["group"], r["method"]): r for r in read("continued_roles_scores")}
    ceiling = {
        r["drawing"]: r for r in read("fixed_reader_limits") if r["given"] == "roles"
    }
    for (arm, t, k), r in s.items():
        assert (
            r["joint"] + r["joint_missing_own"] + r["joint_missing_verify"]
            == r["full_rule"]
        )
        assert r["joint"] <= r["verified"] <= r["complete"] <= r["n"]
        assert r["joint"] <= ceiling[arm]["joint"]
        assert r["full_rule"] <= ceiling[arm]["full_rule"]
        if t == "unseen":
            assert r["complete"] == 0 and r["n"] == 111
        else:
            for f in ("matched", "kind", "side", "correct"):
                assert r[f] == roles[arm, t, k][f]
        if t == "all":
            assert r["n"] == 500
            assert r["full_rule"] == ceilings[arm][k]
            assert r["generation_rejected"] == ceilings[arm]["rejected"]
            for f in (
                "n",
                "matched",
                "t2",
                "verified",
                "t1_fail",
                "joint",
                "own",
                "correct",
                "full_rule",
                "iou_ppm",
                "f1_ppm",
            ):
                assert r[f] == s[arm, "complete", k][f] + s[arm, "incomplete", k][f]
            if k in ("lookup", "model"):
                old = controls[
                    t, ("GC" if arm == "geometry" else "PE")[int(k == "model")]
                ]
                assert all(
                    r[f] == x for f, x in old.items() if f not in ("method", "group")
                )


def test_execution_paired_effects():
    rows = read("masked_context_pairs")
    assert len(rows) == 90
    totals = {
        (r["drawing"], r["method"]): r
        for r in read("masked_context_scores")
        if r["subset"] == "all"
    }
    for r in rows:
        arm, k, f = r["drawing"], r["control"], r["metric"]
        delta = totals[arm, "context"][f] - totals[arm, k][f]
        assert r["higher"] + r["lower"] <= 500
        if not f.endswith("_ppm"):
            assert delta == r["higher"] - r["lower"]
            assert r["ppm"] == delta * 2000
        else:
            assert abs(r["ppm"] - delta / 500) <= 1
