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


def test_margin_crossings_and_retention():
    crossings = table("margins_crossings", "group", "stage")
    conversion = table("conversion_motion", "schedule", "variant")
    direct = conversion["direct", "base"]
    for (g, k), v in crossings.items():
        assert v["new"] == v["equal"] + v["ease"] + v["gather"]
        assert 0 <= v["tiny"] <= v["new"] and 0 <= v["close"] <= v["new"]
        if g == "all":
            assert v["new"] == direct[k + "_bad_new"]
        else:
            assert v["n"] == direct["analytic_pass"]
    scores = table("margins_scores", "method")
    orig = scores["direct",]
    assert orig["retained"] == direct["retained"]
    for r in scores.values():
        assert (
            sum(
                r[k]
                for k in (
                    "original",
                    "unsatisfied",
                    "already",
                    "accepted",
                    "safety",
                    "limit",
                    "budget",
                    "lost",
                    "unchanged",
                )
            )
            == r["n"]
        )
        assert r["extra_um"] <= 1000
        assert (
            0 <= r["retained"] <= r["joint"] <= r["verified"] <= r["n"] == direct["n"]
        )
        assert orig["retained"] + r["gain"] - r["loss"] == r["retained"]


def test_edit_and_assembly_denominators():
    convert = table("conversion_motion", "schedule", "variant")
    for (_, kind), r in convert.items():
        assert r["n"] == 16
        if kind == "edit":
            assert r["available"] + r["no_gather"] + r["solver_failed"] == r["n"]
        for stage in ("analytic", "dxf", "mesh"):
            assert (
                r["retained"]
                <= r[stage + "_pass"]
                <= r[stage + "_valid"]
                <= r["available"]
            )
            assert r["target_retained"] <= r[stage + "_target"] <= r[stage + "_valid"]
    sims = table("assembly_motion", "arm")
    assert set(sims) == {("original_base",), ("direct_base",), ("direct_edit",)}
    for a in sims.values():
        assert (
            a["attempted"] == 1
            and a["eligible"] <= convert["direct", "edit"]["available"]
        )
        assert a["completed"] + a["exception"] <= 1
    ref = table("control_motion", "arm")["reference",]
    for a in [ref, *sims.values()]:
        if a["completed"]:
            assert a["frames"] == a["simulated"] == 240
            assert 0 <= a["seam_mean_um"] <= a["seam_max_um"]
