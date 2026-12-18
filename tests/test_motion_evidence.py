"""Reconcile the sealed feasibility study, original grades and larger motion scores."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def table(stem, *keys):
    data = {}
    with (ROOT / (stem + ".csv")).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            tag = tuple(row.pop(k) for k in keys)
            assert tag not in data
            data[tag] = {k: int(v) for k, v in row.items()}
    assert data
    return data


def test_graph_and_feasibility_partitions():
    funnel = table("capacity_funnel", "group", "method")
    errors = table("capacity_errors", "method")
    limits = table("capacity_limits", "group")
    for (group, method), r in funnel.items():
        cap = limits[group,]
        assert cap["endpoint"] + cap["direction"] + cap["coupled"] == r["blocked"]
        assert r["blocked"] + cap["feasible"] == r["complete"] == cap["complete"]
        assert (
            r["incorrect"] + r["conflict"] + r["remaining"] + r["joint"]
            == cap["feasible"]
        )
        assert r["joint"] <= r["executed"] <= r["full"] <= r["matched"] <= r["complete"]
        assert r["joint"] + r["remaining"] == r["fits"] <= r["full"]
        if group == "all":
            x = errors[method,]
            assert x["n"] == r["incorrect"] == x["one"] + x["multiple"] + x["missing"]
            for k, v in r.items():
                assert (
                    sum(
                        funnel[a, method][k]
                        for a in ("wrong_graph", "graph_only", "exact")
                    )
                    == v
                )
        if group == "graph_only":
            for k, v in r.items():
                assert (
                    funnel["signed_only", method][k]
                    + funnel["graph_unordered", method][k]
                    == v
                )


def test_motion_gate_and_reference():
    scores = table("motion_scores", "support", "method", "schedule")
    original = table("role_draw_scores", "support", "method")
    gate = table("motion_gate", "support", "method", "schedule")
    for key, r in scores.items():
        tag, m, s = key
        base = original[tag, m]
        assert r["valid"] == base["valid"] and r["n"] == base["n"]
        assert r["full_rule"] == base["full_rule"]
        assert r["complete"] == base["complete"]
        if s == "original":
            assert all(r[k] == v for k, v in base.items())
        else:
            j = gate[key]
            assert sum(v for k, v in j.items() if k != "n") == r["n"]
            assert j["satisfied"] == base["self_pass"]
            assert r["self_pass"] == j["satisfied"] + j["accepted"]
            assert r["peak_um"] <= 30000
            assert base["joint"] <= r["joint"] <= r["full_rule"]


def test_motion_pairs():
    scores = table("motion_scores", "support", "method", "schedule")
    pairs = table("motion_pairs", "method", "schedule", "control", "baseline", "metric")
    assert len(pairs) == 33 * 9
    for (m, s, c, b, k), r in pairs.items():
        x, y = scores["all", m, s], scores["all", c, b]
        assert r["higher"] + r["lower"] <= r["n"] == x["n"] == y["n"]
        if k in ("iou_ppm", "f1_ppm"):
            field = k.replace("_ppm", "_sum")
            assert abs(r["delta_ppm"] - (x[field] - y[field]) / r["n"]) <= 0.501
        else:
            diff = x[k] - y[k]
            assert round(diff * 1e6 / r["n"]) == r["delta_ppm"]
            if k not in ("over", "harmed"):
                assert diff == r["higher"] - r["lower"]


def test_response_strata():
    rows = table("response_groups", "group", "schedule")
    scores = table("motion_scores", "support", "method", "schedule")
    for s in ("original", "direct", "staged"):
        r = rows["all", s]
        for k, v in r.items():
            assert sum(z[k] for (g, a), z in rows.items() if a == s and g != "all") == v
        z = scores["all", "program", s]
        for k in ("n", "joint", "verified", "t2", "over", "lost", "reassigned"):
            assert z[k] == r[k]
        assert r["own"] == z["self_pass"]
        assert (
            r["joint"] + sum(v for k, v in r.items() if k.startswith("joint_miss_"))
            == z["full_rule"]
        )
        assert sum(rows[k, s]["n"] for k in ("within20", "within30", "above30")) == 16
