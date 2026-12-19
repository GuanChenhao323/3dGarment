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
