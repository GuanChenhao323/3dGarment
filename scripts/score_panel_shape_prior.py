"""Summarize matched shape restoration, input damage, collateral movement, and paired uncertainty."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from score_drape_cohort import paired
from trace_sparse_repairs import by_id


def summarize(records):
    rows = list(records.values())
    if len(rows) != 488:
        raise ValueError("Expected 488 post-pilot designs")
    arms = [k for k in rows[0] if k != "id"]
    out = {}
    for name in arms:
        values = [r[name] for r in rows]
        raw = [r["raw"] for r in rows]
        differences = paired([v["mae_mm"] for v in values], [v["mae_mm"] for v in raw])
        joint = [
            v["checks_pass"] and v["mae_mm"] <= b["mae_mm"] + 1e-6
            for v, b in zip(values, raw, strict=True)
        ]
        result = {
            "n": len(rows),
            "mean_boundary_mm": float(np.mean([v["mae_mm"] for v in values])),
            "geometric_difference": differences,
            "program_passes": sum(v["checks_pass"] for v in values),
            "program_pass_and_boundary_no_worse": sum(joint),
            "rescued": sum(
                v["checks_pass"] and not b["checks_pass"]
                for v, b in zip(values, raw, strict=True)
            ),
            "lost": sum(
                b["checks_pass"] and not v["checks_pass"]
                for v, b in zip(values, raw, strict=True)
            ),
            "undisturbed_points_now_over_1mm": sum(
                v["unchanged_now_over_1mm"] for v in values
            ),
            "improved_garments": sum(
                v["mae_mm"] < b["mae_mm"] - 1e-6
                for v, b in zip(values, raw, strict=True)
            ),
            "worsened_garments": sum(
                v["mae_mm"] > b["mae_mm"] + 1e-6
                for v, b in zip(values, raw, strict=True)
            ),
        }
        if name != "raw":
            result["covered_panels"] = sum(v["covered_panels"] for v in values)
            result["panels"] = sum(v["all_panels"] for v in values)
        if "vertices" in values[0]:
            vertex = Counter()
            seams = Counter()
            for v in values:
                vertex.update(
                    {k: x for k, x in v["vertices"].items() if k != "frame_peak_mm"}
                )
                seams.update(v["seams"])
            result["vertices"] = dict(vertex)
            result["max_coordinate_frame_difference_mm"] = max(
                v["vertices"]["frame_peak_mm"] for v in values
            )
            result["seams"] = dict(seams)
        out[name] = result
    out["conditional_vs_marginal_boundary"] = paired(
        [r["conditional"]["mae_mm"] for r in rows],
        [r["marginal"]["mae_mm"] for r in rows],
    )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("sparse", "clean", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--view", choices=("sparse", "broad"), default="sparse")
    a = ap.parse_args()
    sparse, clean = by_id(a.sparse), by_id(a.clean)
    if list(sparse) != list(clean):
        raise ValueError("Unpaired clean controls")
    result = {a.view: summarize(sparse), "clean": summarize(clean)}
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
