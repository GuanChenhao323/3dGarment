import csv
from pathlib import Path


def data(name):
    with Path(f"reports/{name}.csv").open(newline="") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_guidance_sources():
    base = {(x["support"], x["method"]): x for x in data("local_draft_scores")}
    rows = data("local_draft_sources")
    assert len(rows) == 18
    for r in rows:
        tag, k, m = r["support"], r["method"], r["metric"]
        assert r["gain"] == sum(
            r[i] for i in ("both", "program", "geometry", "neither")
        )
        assert r["gain"] - r["loss"] == base[tag, k][m] - base[tag, "joint"][m]


def test_projected_changes():
    by = {(x["support"], x["method"]): x for x in data("single_draft_scores")}
    old = {(x["support"], x["method"]): x for x in data("local_draft_scores")}
    assert len(by) == 12
    for (tag, k), x in by.items():
        if k in ("joint", "program"):
            for m in ("incidence", "oriented", "exact", "changed"):
                assert x[m] == old[tag, k][m]
        assert (
            x["joint"]
            <= x["verified"]
            <= x["strict"]
            <= x["complete"]
            <= x["incidence"]
            <= x["n"]
        )
        assert x["joint"] <= min(x["self_pass"], x["full_rule"])
        assert x["exact_joint"] <= x["exact_verified"] <= x["exact"]
        assert x["n"] == sum(
            x[m]
            for m in (
                "valid",
                "solver_failed",
                "relation_rejected",
                "drawing_failed",
                "rejected",
                "unsupported",
            )
        )
    pairs = data("single_draft_pairs")
    assert len(pairs) == 45
    transitions = data("single_draft_changes")
    for r in pairs:
        a, b, m = r["left"], r["right"], r["metric"]
        v = by["all", a][m] - by["all", b][m]
        if m.endswith("_ppm"):
            assert abs(r["ppm"] - v) <= 1
        else:
            assert v == r["gain"] - r["loss"] and v * 2000 == r["ppm"]
        if b == "joint" and m in ("verified", "joint", "complete"):
            group = [t for t in transitions if t["method"] == a]
            assert len(group) == 4 and sum(t["n"] for t in group) == 500
            for k in ("gain", "loss"):
                assert sum(t[m + "_" + k] for t in group) == r[k]
    (flags,) = data("single_draft_gate")
    assert flags["advance"] == min(v for k, v in flags.items() if k != "advance")


def test_paired_figure():
    import xml.etree.ElementTree as ET

    from plot_single_draft import OUT, figure

    svg = figure()
    assert OUT.read_text(encoding="utf8") == svg
    root = ET.fromstring(svg)
    assert root.attrib["viewBox"] == "0 0 1150 422"
    labels = [e.text for e in root.findall(".//{*}text")]
    assert {"Panel graph", "Complete match", "Joint success", "Verified"} <= set(labels)
    assert sum(s.startswith(("+", "-")) or s == "0" for s in labels) >= 15
