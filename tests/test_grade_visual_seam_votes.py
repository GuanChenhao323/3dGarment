import pytest
from audit_ordered_instructions import annotated, rings

from experiments.structure import grade_visual_seam_votes as g


def test_cyclic_requires_one_consistent_placement():
    links = [(("a", 0), ("b", 0), 1)]
    data = ({"a": 2, "b": 1}, links)
    t = annotated(data, ops=[0])
    targets = (rings(t, True), rings(t, False))
    assert all(g.cyclic(data, [0], *targets).values())
    got = g.cyclic(({"a": 3, "b": 1}, links), [0], *targets)
    assert got["full"] and not got["positions"] and not got["common"]
    wrong = g.cyclic(data, [["ease", 0, 0.05]], *targets)
    assert wrong["positions"] and not wrong["kind"] and not wrong["common"]


@pytest.mark.parametrize(
    ("margin", "lo", "delta", "ok"),
    [(5, 1, -2000, 1), (5, 1, -2001, 0), (4, 1, 0, 0), (6, 0, 0, 0)],
)
def test_gate(margin, lo, delta, ok):
    scores = [
        {
            "method": k,
            "support": "all",
            "joint": 80 + (margin if k == "pooled" else 0),
            "verified": 90,
            "t1_fail": 6,
        }
        for k in g.METHODS
    ]
    pairs = [
        {
            "support": "all",
            "control": "program",
            "metric": m,
            "lo_ppm": lo,
            "delta_ppm": delta,
        }
        for m in ("joint", "iou_ppm", "f1_ppm")
    ]
    assert g.gate(scores, pairs) == {"gain": margin, "advance": ok}
    next(v for v in scores if v["method"] == "frequency")["joint"] = 80 + margin
    assert not g.gate(scores, pairs)["advance"]


def test_visual_tables():
    from tests.test_plan_evidence_tables import read

    votes = read("visual_votes")
    pairs = read("visual_vote_pairs")
    assert read("visual_vote_gate") == [g.gate(votes, pairs)]
    a = {(r["support"], r["method"]): r for r in votes}
    assert len(a) == len(g.TAGS) * len(g.METHODS) == len(votes)
    old = {(r["support"], r["method"]): r for r in read("allowance_projection")}
    cyclic = {
        r["support"]: r
        for r in read("contact_program_scores")
        if r["method"] == "coupled"
    }
    for (tag, method), r in a.items():
        assert (
            r["n"] == g.TAGS[tag]
            and r["valid"]
            + r["solver_failed"]
            + r["generation_rejected"]
            + r["relation_rejected"]
            == r["n"]
        )
        assert r["joint"] <= min(r["full_rule"], r["verified"], r["self_pass"])
        assert r["verified"] <= min(r["complete"], r["t2"])
        assert r["attached"] <= min(
            r["full_rule"], r["satisfied"], a[tag, "mode"]["verified"]
        )
        assert r["over"] == a[tag, "raw"]["over"] + r["harmed"] - r["fixed"]
        assert (
            r["hits"]
            == r["plain_hits"] + r["ease_hits"] + r["gather_hits"]
            <= r["matched"]
        )
        assert (
            r["common"] <= min(r["full"], r["positions"])
            and r["full"] <= r["direction"] <= r["kind"] <= r["ordered"]
        )
        assert (
            r["ordered"] == cyclic[tag]["oriented"]
            and r["positions"] == cyclic[tag]["exact"]
        )
        assert r["peak_um"] <= 10000
        if method == "program":
            assert r["changes"] == r["changed"] == 0
            for k in ("kind", "direction", "full", "common"):
                assert r[k] == cyclic[tag][k]
        if method in g.sp.OLD:
            for k, v in old[tag, method].items():
                if k not in ("changed", "moved"):
                    assert r[k] == v
    for r in read("visual_vote_changes"):
        v = a[r["support"], r["method"]]
        assert r["attach_gain"] - r["attach_loss"] == v["joint"] - v["attached"]
        assert r["verified_only"] + v["joint"] == v["verified"]
        assert r["commands_only"] + v["joint"] + r["both_not_self"] == v["full_rule"]
    assert len(pairs) == len(g.METRICS) * len(g.PAIRS) * len(g.TAGS)
    for r in pairs:
        tag, k = r["support"], r["metric"]
        v = a[tag, r["method"]]
        b = a[tag, r["control"]]
        if k.endswith("_ppm"):
            assert abs(v[k] - b[k] - r["delta_ppm"]) <= 1
        else:
            assert v[k] - b[k] == r["rise"] - r["fall"]
            assert r["delta_ppm"] == round(1e6 * (v[k] - b[k]) / v["n"])
        assert r["lo_ppm"] <= r["hi_ppm"]


def test_independent_role_accounting():
    from experiments.structure.check_visual_seam_votes import correctness, pair

    obj = {"stitches": [[["p", 1], ["q", 2], 1]]}
    u, v = ["u", 2], ["v", 0]
    links = [{"source": "gt_match", "gt": [u, v], "type": "gather"}]
    t = {pair(u, v): ("gather", tuple(v), 1.25, 150)}
    for op, ok in [
        (0, 0),
        (["gather", 0, 1.25], 0),
        (["gather", 1, 1.26], 1),
        (["gather", 1, 1.29], 0),
    ]:
        assert correctness(obj, [op], t, links)[pair(u, v)] == (ok, op)


def test_votes_by_type():
    from tests.test_plan_evidence_tables import read

    rows = read("visual_vote_seams")
    x = {(r["set"], r["method"], r["role"]): r for r in rows}
    assert len(rows) == len(x) == 3 * len(g.sp.METHODS) * 4
    top = {r["method"]: r for r in read("visual_votes") if r["support"] == "all"}
    for (subset, method, kind), r in x.items():
        prev = x[subset, "program", kind]
        assert r["three"] - prev["three"] == r["gain"] - r["loss"]
        assert r["three"] <= r["side"] <= r["kind"] <= r["match"] <= r["target"]
        if subset == "complete":
            assert r["n"] == top[method]["complete"] and r["match"] == r["target"]
        if subset == "all":
            assert r["n"] == 500
            for k in (
                "n",
                "target",
                "match",
                "pred",
                "kind",
                "side",
                "three",
                "gain",
                "loss",
                "changed",
            ):
                assert r[k] == sum(
                    x[t, method, kind][k] for t in ("complete", "partial")
                )
            hit = {
                "all": "hits",
                "seam_equal": "plain_hits",
                "ease": "ease_hits",
                "gather": "gather_hits",
            }[kind]
            assert r["three"] == top[method][hit]
        if kind == "all":
            for k in (
                "target",
                "match",
                "pred",
                "kind",
                "side",
                "three",
                "gain",
                "loss",
                "changed",
            ):
                assert r[k] == sum(
                    x[subset, method, t][k] for t in ("seam_equal", "ease", "gather")
                )


def test_vote_plot():
    from xml.etree import ElementTree

    from experiments.structure.plot_visual_seam_votes import ROOT, figure

    svg = figure()
    ElementTree.fromstring(svg)
    assert (ROOT / "paper/visual_seam_votes.svg").read_text(encoding="utf8") == svg
