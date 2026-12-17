"""Check the sealed allocations including raw tolerances and paired intervals."""

import argparse
import sys
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cone import ARMS, CONTRASTS, tables
from neutral_decisions import decide
from plan_conditional_links import private
from predict_stitch_program import digest


def validate(z):
    if set(z) != set(ARMS):
        raise ValueError("Incomplete comparison")
    for s in z.values():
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
            raise ValueError("Dropped prediction")
        if not (
            s["verified"] <= s["strict"] <= s["complete"] <= s["valid"]
            and s["strict"] <= s["t2"]
            and s["joint"] == s["verified"] * s["full_rule"] * s["self_pass"]
            and s["peak_um"] <= 10000
        ):
            raise ValueError("Inconsistent scores")
        if s["valid"] and abs(s["end_um"] - s["pre_um"]) > s["peak_um"] + 1:
            raise ValueError("Impossible motion change")


def run(root, published):
    private(root)
    out = root / "cone_grade"
    m, f = inputs(out, "all", "grade_cone")
    if any(digest(root / k / "all/done.json") != v for k, v in m["sources"].items()):
        raise ValueError("Changed source")
    rows = [checked(out, f, i) for i in range(1, 501)]
    for row in rows:
        validate(row["scores"])
    data = tables(rows)
    for k, v in data.items():
        if render(v) != (out / "all" / k).read_bytes():
            raise ValueError("Changed results")
    design = {
        r["control"]: r["lo_ppm"]
        for r in data["pairs.csv"]
        if r["support"] == "all" and r["metric"] == "verified"
    }
    exact = {
        r["control"]: r["lo_ppm"]
        for r in data["clusters.csv"]
        if r["scope"] == "exact" and r["metric"] == "verified"
    }
    decisions = []
    for a, b in CONTRASTS:
        change = [
            {k: r[a][k] - r[b][k] for k in ("joint", "t1_fail", "iou_ppm", "f1_ppm")}
            for r in (row["scores"] for row in rows)
        ]
        decisions.append(decide(b, design[b], exact[b], change))
    raw = render(decisions)
    if published and raw != Path("reports/cone_decisions.csv").read_bytes():
        raise ValueError("Changed decision")
    sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
