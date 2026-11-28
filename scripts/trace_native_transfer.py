"""Follow the same native stitch from deployed 2D constraints to paired 3D errors."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from calibrate_seam_residuals import relations, residual
from compare_visible_repairs import pair
from native_stitch_indices import load_indexed_native
from trace_sparse_repairs import by_id


def analyze(case, study, record):
    gid = case["id"]
    sid = gid.split("__")[-1]
    specs = {
        arm: load_indexed_native(
            study / sid / arm / (sid + "_specification.json"), derive_flip=False
        )
        for arm in ("raw", "model", "length")
    }
    graph = relations(record["messages"][-1]["content"][0]["text"])
    rows = []
    for s in case["seams"]:
        i = s["native_stitch"]
        group = s["group"]
        tol_type = "gather" if group == "initially_passing_gather" else "seam_equal"
        edges = [pair(indexed[i].a, indexed[i].b) for _, indexed in specs.values()]
        if len(set(edges)) != 1:
            raise ValueError("Inconsistent native seam identities")
        k = edges[0]
        (declaration,) = graph[k]
        if declaration[0] != tol_type:
            raise ValueError("Wrong native seam declaration")
        errors = {
            arm: abs(residual(k, [p.edge(edge).length() for edge in k], declaration)[1])
            for arm, (p, _) in specs.items()
        }
        for comp in ("raw", "length"):
            r = {
                "id": gid,
                "native_stitch": i,
                "group": group,
                "comparator": comp,
                "model_minus_comparator_2d_residual_mm": errors["model"] - errors[comp],
            }
            if "model" in s["arms"] and comp in s["arms"]:
                for metric in ("position_mm", "arc_error_mm"):
                    r[metric] = s["arms"]["model"][metric] - s["arms"][comp][metric]
            rows.append(r)
    return rows


def direction(value, eps):
    if value < -eps:
        return "improved"
    if value > eps:
        return "worsened"
    return "tied"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "records", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    args = ap.parse_args()
    metrics = json.loads((args.study / "metrics.json").read_text())
    ids = (args.study / "ids.txt").read_text().splitlines()
    if [r["id"] for r in metrics["cases"]] != ids or len(set(ids)) != 36:
        raise ValueError("Expected the full prospective cohort")
    source = by_id(args.records, 500)
    rows = [
        r
        for case in metrics["cases"]
        for r in analyze(case, args.study, source[case["id"] + ":geo2con"])
    ]
    counts = defaultdict(Counter)
    for r in rows:
        d = direction(r["model_minus_comparator_2d_residual_mm"], 0.1)
        group = "/".join((r["comparator"], r["group"], d))
        counts[group]["seams"] += 1
        if "position_mm" in r:
            counts[group]["paired_drapes"] += 1
            for m in ("position_mm", "arc_error_mm"):
                counts[group][m + "_" + direction(r[m], 1e-6)] += 1
    with args.out.open("x") as stream:
        json.dump({"summary": counts, "seams": rows}, stream, indent=2)


if __name__ == "__main__":
    main()
