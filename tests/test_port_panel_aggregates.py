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


def test_structure_lists_and_renaming():
    for part, n in (("first", 16), ("all", 500)):
        ties = table("port_graph_ties_" + part, ("part", "method"))
        classes = table("port_classes_" + part, ("method",))
        for method in ("plain", "typed"):
            a, b = ties[part, method], classes[method,]
            assert a["n"] == n == b["n"]
            assert a["first_plan"] == a["first_graph"] == a["first_contour"] == n
            assert 0 == a["lead_tie"] <= a["ties"] <= n
            assert a["distinct_contours"] == b["named_contours"]
            assert a["distinct_graphs"] == b["named_graphs"]
            assert b["named_count"] == 4 * n
            assert b["named_graphs"] <= b["named_contours"] <= 4 * n
            assert b["lost_contours"] == b["named_contours"] - b["named_graphs"]
            assert b["lost_variant"] <= b["duplicated"] <= n
            assert b["unique_graphs"] == b["named_graphs"] + b["added_contours"]
            assert b["unique_graphs"] <= 4 * n - b["incomplete"]
            assert 4 * n <= b["used"] <= b["returned"] <= 64 * n
            if part == "first":
                assert a["different_graph"] == 0
                assert a["different_contour"] <= a["changed"]


def test_paired_graphic_uses_published_rows():
    from experiments.structure.plot_port_contrasts import figure

    assert (REPORTS.parent / "paper" / "port_contrasts.svg").read_text(
        encoding="utf8"
    ) == figure()
    a = table("late_port_pairs", ("support", "method", "control", "metric"))
    change = a["all", "typed", "late", "full"]
    assert change["rise"] == change["fall"] == 2
    assert change["lo_ppm"] < 0 < change["hi_ppm"]


def test_s58_to_s60_controls():
    keys = ("support", "method")
    early = table("port_drawings", keys)
    late = table("late_port_drawings", keys)
    for (tag, m), r in late.items():
        if m != "late":
            assert r == early[tag, m]
        else:
            for k, v in r.items():
                if k.startswith(("raw_", "equal_")) and not k.endswith("attached"):
                    assert v == early[tag, "plain"][k]
        assert not r["rejected"]
        assert r["program_joint"] <= r["program_verified"] <= r["program_t2"]
    assert (
        early["all", "typed"]["program_joint"]
        == late["all", "late"]["program_joint"]
        == 68
    )
    assert early["all", "plain"]["program_joint"] == 50
    assert all(
        early["novel", m]["program_joint"] == 0
        for m in ("plain", "structure", "typed", "readout")
    )


def test_independent_graph_replay_and_diversity():
    solved = table("port_certificates_all", ("method",))
    choices = table("port_menu_scores", ("support", "method"))
    hits = table("port_class_hits", ("support", "method", "metric"))
    for (m,), r in solved.items():
        assert r["n"] == r["certified"] == r["prior_complete"] == r["exact8"] == 500
        assert r["max_gap_1e8"] == 0
        assert (
            choices["novel", m]["graph_4"] == hits["novel", m, "graph"]["distinct"] == 6
        )
        for tag in ("all", "novel", "unseen"):
            z = choices[tag, m]
            assert z["graph_1"] + z["graph_rise"] - z["graph_fall"] == z["graph_chosen"]
            assert z["graph_1"] <= z["graph_2"] <= z["graph_4"]
            assert z["candidates"] == 4 * z["n"]
            for metric in ("positions", "graph", "full", "common"):
                row = hits[tag, m, metric]
                assert row["distinct"] - row["named"] == row["rise"] - row["fall"]


def test_acceptance_and_rematching():
    early = table("late_port_drawings", ("support", "method"))
    scores = table("port_acceptance", ("support", "method", "policy"))
    drift = table("port_drift", ("support", "policy"))
    components = table("port_drift_components", ("support", "arm", "sign"))
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        for name in ("raw", "always_program", "complete_program", "complete_equal"):
            v = drift[tag, name]
            assert scores[tag, "late", name] == v and v["n"] == n
            if name == "always_program":
                for k in ("t2", "iou_ppm", "f1_ppm", "joint", "verified"):
                    assert v[k] == early[tag, "late"]["program_" + k]
        for arm in ("program", "equal"):
            v = [components[tag, arm, s] for s in ("1", "-1")]
            assert all(r["edge"] + r["panel"] == r["net"] for r in v)
            assert (
                sum(r["net"] for r in v)
                == drift[tag, "complete_" + arm]["f1_ppm"] - drift[tag, "raw"]["f1_ppm"]
            )
    a = [components["all", "program", s] for s in ("1", "-1")]
    assert sum(r["panel_swap"] for r in a) == sum(r["changed"] for r in a) == 13
    assert sum(r["edge_changed"] for r in a) == 1
    assert drift["all", "guard_program"]["joint"] == 64
    assert not any(
        r["passed"] for r in table("port_acceptance_gate", ("policy",)).values()
    )
