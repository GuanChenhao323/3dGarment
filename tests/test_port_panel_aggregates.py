"""Check published development counts without any private inputs."""

import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def table(name, keys):
    result = {}
    with (REPORTS / (name + ".csv")).open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in keys)
            assert key not in result
            result[key] = {k: int(v) for k, v in row.items()}
    return result


def test_layout_pairs_and_fixed_readers():
    early = table("port_layouts", ("support", "method"))
    late = table("late_port_layouts", ("support", "method"))
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        for m in ("typed", "plain"):
            assert all(late[tag, m][k] == v for k, v in early[tag, m].items())
        for m in ("local", "late", "shift", "repeat"):
            model = late[tag, m]
            base = early[tag, "typed" if m == "repeat" else "plain"]
            assert model["n"] == n and not model["rejected"]
            for k in (
                "graph",
                "ordered",
                "positions",
                "both",
                "panel_count",
                "stitch_count",
            ):
                assert model[k] == base[k]
            assert (
                model["common"]
                <= model["full"]
                <= model["direction"]
                <= model["kind"]
                <= model["ordered"]
            )
            if m == "repeat":
                assert not model["changed"]
    for label, scores in (("port_layout_pairs", early), ("late_port_pairs", late)):
        pairs = table(label, ("support", "method", "control", "metric"))
        for (tag, m, b, k), p in pairs.items():
            expected = scores[tag, m][k] - scores[tag, b][k]
            assert p["net"] == p["rise"] - p["fall"] == expected
            assert p["delta_ppm"] == round(1e6 * expected / scores[tag, m]["n"])
    assert late["all", "late"]["full"] == late["all", "typed"]["full"] == 110
    assert late["all", "shift"]["full"] == 91


def test_support_and_novelty_conservation():
    counts = table("port_layouts", ("support", "method"))
    support = table("port_capacity", ("scope", "method", "condition"))
    selected = table("selected_structures", ("support", "method", "level"))
    for (tag, m), v in counts.items():
        for level in ("graph", "positions"):
            a = selected[tag, m, level]
            assert a["n"] == v["n"]
            assert a["new_hit"] + a["old_hit"] == v[level]
            assert a["new_hit"] <= a["new"] <= v["n"]
            assert a["unique_new"] <= min(a["new"], a["distinct"])
            if tag == "all" or (tag, level) in (
                ("unseen", "positions"),
                ("novel", "graph"),
            ):
                total = a["new_hit"] + a["old_for_new"] + a["wrong_new_for_new"]
                assert total == (42 if level == "graph" else 111)
        if m == "coupled":
            continue
        bound = v["n"]
        for k in ("shape", "roles", "full"):
            r = support[tag, m, k]
            assert not r["unknown"]
            assert r["hits"] <= r["supported"] <= min(bound, r["local"])
            bound = r["supported"]
        assert support[tag, m, "shape"]["hits"] == v["positions"]
        assert support[tag, m, "full"]["hits"] == v["common"]
