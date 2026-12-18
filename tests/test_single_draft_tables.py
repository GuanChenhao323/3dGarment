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


def test_gap_accounting():
    rows = data("single_draft_gaps")
    changes = data("single_draft_changes")
    assert len(rows) == 6
    for r in rows:
        k = r["method"]
        subset = [v for v in changes if v["method"] == k]
        assert r["n"] == sum(
            r[t] for t in ("wrong", "panel", "edge", "tied", "limited", "complete")
        )
        assert (
            r["blocked"] <= r["eligible"] <= min(r["oriented"], r["n"] - r["complete"])
        )
        assert r["joint"] <= r["verified"] <= r["complete_t2"] <= r["complete"]
        if r["subset"] == "graph_gain":
            (gain,) = [z for z in subset if z["before"] == 0 and z["after"] == 1]
            assert (r["n"], r["complete"], r["verified"]) == (
                gain["n"],
                gain["complete_gain"],
                gain["verified_gain"],
            )
        elif r["subset"] == "verified_loss":
            assert (
                r["n"] == sum(z["verified_loss"] for z in subset) and not r["verified"]
            )
        else:
            assert r["subset"] == "match_loss"
            assert (
                r["n"] == sum(z["complete_loss"] for z in subset) and not r["complete"]
            )


def test_signed_reach_uses_all_components(monkeypatch):
    import single_draft_gaps as gaps

    g = (
        {"a": 3, "b": 3, "c": 3, "d": 3},
        [(("a", 0), ("b", 0), 0), (("c", 0), ("d", 0), 0)],
    )
    labels = {tuple(sorted((x, y))): ("gather", x, 1.1, 100) for x, y, _ in g[1]}
    monkeypatch.setattr(gaps, "locked", lambda p: set())
    monkeypatch.setattr(
        gaps, "bound", lambda p, op, pins: 4 if op[1][0] in ("c", "d") else 0
    )
    assert not gaps.reach(None, g, g, labels)
    monkeypatch.setattr(
        gaps, "bound", lambda p, op, pins: 0 if op[1][0] in ("a", "c") else 4
    )
    assert gaps.reach(None, g, g, labels)
