"""Apply the development decision separately to label, policy and loss contrasts."""

import argparse
import sys
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_neutral_joint import METHODS, tables
from plan_conditional_links import private
from predict_stitch_program import digest


def decide(control, design, graph, values):
    """Continuous tolerances are inclusive. Use exact sums before rounding."""
    if not values:
        raise ValueError("Empty group")
    flags = {
        "positive_design": int(design > 0),
        "positive_graph": int(graph > 0),
        "cut_safe": int(sum(x["t1_fail"] for x in values) <= 0),
        "joint_safe": int(sum(x["joint"] for x in values) >= 0),
        "iou_safe": int(sum(x["iou_ppm"] for x in values) >= -2000 * len(values)),
        "f1_safe": int(sum(x["f1_ppm"] for x in values) >= -2000 * len(values)),
    }
    return {
        "control": control,
        "n": len(values),
        "design_lo_ppm": design,
        "graph_lo_ppm": graph,
        **flags,
        "passes": int(all(flags.values())),
    }


def check_row(scores):
    if set(scores) != set(METHODS):
        raise ValueError("Missing policy")
    raw = scores["raw"]
    if raw["peak_um"] or raw["fixed"] or raw["harmed"]:
        raise ValueError("Unexpected raw movement")
    for s in scores.values():
        if (
            sum(
                s[k]
                for k in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "valid",
                )
            )
            != 1
        ):
            raise ValueError("Invalid failure accounting")
        if not (
            s["verified"] <= s["strict"] <= s["complete"] <= s["valid"]
            and s["strict"] <= s["t2"]
            and s["peak_um"] <= 10000
        ):
            raise ValueError("Verification or motion mismatch")
        if s["valid"] and (
            raw["matched"] != s["matched"]
            or raw["over"] != s["over"] + s["fixed"] - s["harmed"]
        ):
            raise ValueError("Changed error addresses")
        if (
            s["hits"] != sum(s[k] for k in ("plain_hits", "ease_hits", "gather_hits"))
            or s["joint"] != s["verified"] * s["full_rule"] * s["self_pass"]
        ):
            raise ValueError("Rule agreement mismatch")


def run(root, published):
    private(root)
    out = root / "neutral_grade"
    m, f = inputs(out, "all", "grade_neutral_joint")
    if any(digest(root / k / "all/done.json") != v for k, v in m["sources"].items()):
        raise ValueError("Frozen inputs changed")
    rows = [checked(out, f, i) for i in range(1, 501)]
    for r in rows:
        check_row(r["scores"])
    t = tables(rows)
    for k, v in t.items():
        if render(v) != (out / "all" / k).read_bytes():
            raise ValueError("Different table " + k)
    design = {
        r["control"]: r["lo_ppm"]
        for r in t["pairs.csv"]
        if r["metric"] == "verified"
        and r["support"] == "all"
        and r["method"] == "interval"
    }
    graph = {
        r["control"]: r["lo_ppm"]
        for r in t["clusters.csv"]
        if r["metric"] == "verified"
        and r["scope"] == "exact"
        and r["method"] == "interval"
    }
    decisions = []
    for b in ("ease_count", "equal", "categorical"):
        change = [
            {
                k: s["interval"][k] - s[b][k]
                for k in ("joint", "t1_fail", "iou_ppm", "f1_ppm")
            }
            for s in (r["scores"] for r in rows)
        ]
        decisions.append(decide(b, design[b], graph[b], change))
    raw = render(decisions)
    if published and Path("reports/neutral_joint_decisions.csv").read_bytes() != raw:
        raise ValueError("Changed decisions")
    sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
