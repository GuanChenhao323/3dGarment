"""Bind the short paper to the public generation, transfer and resampling records."""

import re
from xml.etree import ElementTree

from paper.build_generation import HERE, Paper
from paper.plot_seam_contrasts import comparisons, draw
from tests.test_plan_evidence_tables import read

TEXT = (HERE / "brief.md").read_text(encoding="utf8")


def test_brief_sources_and_figures():
    p = Paper(brief=True)
    tex = p.generate()
    assert tex.count(r"\bibitem{") == len(p.cited) == 11
    assert set(re.findall(r"\\cite\{r([^}]+)\}", tex)) == set(p.cited)
    assert "sewcert" in p.cited and "Bo Xing, Jingyu Hu" in tex
    assert "No results from the reserved test" in tex
    assert "2,000 images" in tex and "No results from the reserved test" in TEXT
    assert tex.count(r"\includegraphics") == len(p.figures) == 4
    for name in p.figures:
        assert tex.count("{" + name + ".pdf}") == 1
        assert (HERE / (name + ".svg")).is_file()
    assert tex.count(r"\begin{tabular*}") == 1
    full = (HERE / "manuscript.md").read_text(encoding="utf8")
    assert [x for x in TEXT.splitlines() if x.startswith("|")] == [
        x for x in full.splitlines() if x.startswith("|")
    ][:11]


def test_paired_figure():
    source = (HERE / "seam_contrasts.svg").read_text(encoding="utf8")
    assert draw() == source
    tree = ElementTree.fromstring(source)
    dots = tree.findall("{*}circle")
    assert len(dots) == 8
    vs = list(comparisons())
    assert len(vs) == 7
    for (_, _, a, b), dot in zip(vs, dots[:-1], strict=True):
        gain = int(a["higher"]) - int(a["lower"])
        assert float(dot.attrib["cx"]) == 583 + gain * 5
        for row in (a, b):
            assert (
                458
                <= 583 + 25 * int(row["lo_ppm"]) / 10000
                <= float(dot.attrib["cx"])
                <= 583 + 25 * int(row["hi_ppm"]) / 10000
                <= 883
            )
    a, b = vs[4][2:]
    for key, value in (
        ("lo_ppm", -4377),
        ("hi_ppm", 87454),
        ("max_gain", 11),
        ("groups", 325),
    ):
        assert int(b[key]) == value
    assert (a["higher"], a["lower"]) == ("20", "3")
    assert "[-0.44,8.75]" in TEXT and "1.6 to 5.4" in TEXT


def test_calibration_and_limits():
    t = {r["method"]: r for r in read("target_replay")}
    assert (t["raw"]["t2"], t["equal"]["t2"], t["predicted"]["t2"]) == (282, 174, 448)
    assert t["equal"]["gather_harm"] == 2220 and "2,220" in TEXT
    (trial,) = [r for r in read("target_joint") if r["method"] == "predicted"]
    assert trial["t2"] - trial["t2_cut"] == 64
    assert "64 with cutting failures" in TEXT
    (x,) = [
        r
        for r in read("degree_selection_errors")
        if r["arm"] == "structure" and r["group"] == "novel"
    ]
    assert [x[k] for k in ("n", "no_count", "no_graph", "missed", "hit")] == [
        42,
        26,
        2,
        8,
        6,
    ]
    assert "six of 14 available graphs" in TEXT
    external = {
        r["method"]: r
        for r in read("external_8b_transfer_scores")
        if r["support"] == "all"
    }
    for k, n in (("geometry_raw", 8), ("program_emitted", 2)):
        r = external[k]
        assert (r["n"], r["gt_links"], r["panel_count"], r["exact"]) == (
            112,
            1536,
            n,
            0,
        )
    assert "1,536 undirected stitch addresses" in TEXT
