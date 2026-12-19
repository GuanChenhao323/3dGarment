from xml.etree import ElementTree

from choose_edit_preservation import preserve
from grade_edit_preservation import decision, resolve
from plot_locked_response import ROOT, figure
from verify_locked_response import accepts

from tests.test_locked_edge_response import toy
from tests.test_plan_evidence_tables import read


def test_preservation_uses_either_role():
    p = toy()
    a, b = ("a", 0), ("b", 0)
    row = {
        "index": 0,
        "ops": {"model": ["gather", a, b, 1.5], "lookup": ["seam_equal", a, b]},
    }
    assert preserve(p, row)["keep"]
    p.panels["a"].vertices[1, 0] = 103.0
    p.panels["a"].sync_edges()
    assert preserve(p, row)["keep"]
    p.panels["a"].vertices[1, 0] = 103.1
    p.panels["a"].sync_edges()
    assert not preserve(p, row)["keep"]
    p.panels["a"].vertices[1, 0] = 150.0
    p.panels["a"].sync_edges()
    assert preserve(p, row)["keep"]
    assert accepts({a: 150.0, b: 100.0}, ("gather", a, b, 1.5))
    assert not accepts({a: 150.0, b: 100.0}, ("gather", b, a, 1.5))


def test_switch_agrees_with_archived_edits():
    data = read("preserve_outcomes")
    d = {(r["arm"], r["group"], r["method"]): r for r in data}
    assert decision({"preserve_outcomes.csv": data}) == (False, True)
    base = {(r["arm"], r["group"], r["reader"]): r for r in read("locked_paths")}
    for (arm, g, k), r in d.items():
        assert (
            r["edits"]
            == r["blocked"] + r["limited_miss"] + r["reached_miss"] + r["target"]
        )
        assert r["success"] <= r["target"]
        if (arm, g, k) in base:
            old = base[arm, g, k]
            assert old["success"] == r["success"] and old["rate_ppm"] == r["ppm"]
        if "_" in g:
            same = d[arm, g, resolve(k, g.startswith("keep"))]
            assert all(
                r[f] == same[f] for f in ("ppm", "success", "harm", "cut", "target")
            )
        else:
            split = (
                ("valid", "invalid") if g == "matched" else ("keep_" + g, "change_" + g)
            )
            for f in (
                "target",
                "edits",
                "success",
                "harm",
                "cut",
                "keep",
                "limited_miss",
                "blocked",
            ):
                assert r[f] == sum(d[arm, j, k][f] for j in split)
    for r in read("preserve_pairs"):
        a, g, k = r["arm"], r["group"], r["control"]
        assert abs(d[a, g, "adapt_model"]["ppm"] - d[a, g, k]["ppm"] - r["ppm"]) <= 1


def test_figure_uses_tables():
    s = figure()
    assert ElementTree.fromstring(s).tag.endswith("svg")
    assert (ROOT / "paper/locked_response.svg").read_text(encoding="utf8") == s
