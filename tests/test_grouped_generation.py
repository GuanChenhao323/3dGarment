"""Check aggregate denominators, the paired evidence and publication references."""

import csv
import re
from pathlib import Path

from paper.build_generation import Paper

ROOT = Path(__file__).resolve().parents[1]


def table(k):
    with (ROOT / "reports" / (k + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_grouped_evidence():
    old = {}
    for k, arm in (
        ("generation_contrasts", "program_predicted"),
        ("lookup_pairs", "program_emitted"),
    ):
        for row in table("paired8_" + k):
            if row["method"] == arm and row["support"] == "all":
                old[row["control"], row["metric"]] = row
    rows = table("groupgen_effects")
    assert (
        len({(v["grouping"], v["control"], v["metric"]) for v in rows})
        == len(rows)
        == 34
    )
    for v in rows:
        r = old[v["control"], v["metric"]]
        assert (
            int(v["n"]) == 500
            and int(v["groups"]) == {"contour": 325, "sewn": 262}[v["grouping"]]
        )
        assert (v["gains"], v["losses"], v["delta_ppm"]) == (
            r["higher"],
            r["lower"],
            r["ppm"],
        )
        net = int(v["gains"]) - int(v["losses"])
        assert net - int(v["max_gain"]) == int(v["leave_min"])
        assert net - int(v["min_gain"]) == int(v["leave_max"])
        if v["control"] == "program_equal" and v["metric"] == "verified":
            assert net == 17 and int(v["max_gain"]) == 11
            assert int(v["lo_ppm"]) < 0 < int(v["hi_ppm"])
        if v["control"] == "geometry_raw":
            assert int(v["lo_ppm"]) > 0


def test_article_rendering_source():
    article = Paper()
    tex = article.generate()
    assert set(re.findall(r"\\cite\{r([^}]+)\}", tex)) == set(article.refs)
    assert tex.count(r"\bibitem{") == len(article.refs) == 26
    assert r"\cite{rsewcert}" in tex and "Bo Xing, Jingyu Hu" in tex
    assert r"\cite{r2201.13063}" in tex and r"\cite{r2511.21631}" in tex
    assert r"\cite{r2610.20651}" in tex and "Alejandro Rodriguez" in tex
    assert r"\cite{r2608.30550}" in tex and "Yinwen Lu" in tex
    assert r"\cite{r2612.24894}" in tex and "Hikaru Suzuki" in tex
    assert tex.count(r"\includegraphics") == 10 and tex.count(r"\begin{tabular*}") == 2
    assert tex.count("{sewn_order_transfer.pdf}") == 1
    for name in (
        "one_stitch",
        "free_competition",
        "fidelity_survival",
        "height_routing",
        "gather_attrition",
        "panel_swap",
        "closure_transfer",
        "locked_response",
        "discordant_assembly",
    ):
        assert tex.count("{" + name + ".pdf}") == 1
    assert "13 additional passes" in tex and "14 gains and 11 losses" in tex
    assert tex.count(r"\section{") == 6 and "no reported outcome" in tex
    assert "17 net gains" in tex and "22 cases" in tex
    assert "3.40" in tex and "+0.70" in tex and "8.75" in tex
    assert "](../" not in tex
