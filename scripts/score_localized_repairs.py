"""Pair the four frozen localization arms with standard repairs on the post-pilot 488."""

import argparse
import json
from pathlib import Path

import numpy as np
from trace_sparse_repairs import by_id


def metrics(rows):
    geo = [r["geometry"] for r in rows]
    points = sum(r["points"] for r in geo)
    changed = sum(r["changed_input_points"] for r in geo)
    return {
        "accepted_and_checked": sum(r["joint"] for r in rows),
        "joint_with_boundary_mae_no_worse_than_input": sum(
            r["preserved_joint"] for r in rows
        ),
        "mean_garment_mae_mm": sum(r["mae_mm"] for r in geo) / len(rows),
        "changed_points": changed,
        "changed_mae_mm": sum(r["changed_error_sum_mm"] for r in geo) / changed
        if changed
        else None,
        "originally_unchanged_points": points - changed,
        "originally_unchanged_now_over_1mm": sum(
            r["unchanged_now_over_1mm"] for r in geo
        ),
    }


def metric_array(rows, key):
    return np.asarray(
        [r["geometry"][key] if key == "mae_mm" else r[key] for r in rows], dtype=float
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("geometry", "localized", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    args = ap.parse_args()
    full, experiment = by_id(args.geometry), by_id(args.localized)
    if len(full) != 500 or list(full)[12:] != list(experiment):
        raise ValueError("Expected matched, ordered post-pilot cohort")
    method_names = (
        "quadratic_0.05",
        "quadratic_0.98",
        "group_l1_0.05",
        "group_l1_0.98",
    )
    arms = {k: [] for k in ("raw", "standard", "bounded", *method_names)}
    for gid, row in experiment.items():
        ref = full[gid]
        if ref["raw"] != row["raw"] or set(row["arms"]) != set(method_names):
            raise ValueError("Incompatible input geometry or localization arms")
        raw = row["raw"]
        for name, entries in arms.items():
            if name in row["arms"]:
                method = row["arms"][name]
                g, joint = method["geometry"], method["joint"]
            else:
                g = ref[name]
                accepted = ref["solver_accepted"] or (
                    name == "bounded" and ref.get("budget_recovered", False)
                )
                joint = g["checks_pass"] and (name == "raw" or accepted)
            if (
                g["points"] != raw["points"]
                or g["changed_input_points"] != raw["changed_input_points"]
            ):
                raise ValueError("Mismatched boundary samples")
            entries.append(
                {
                    "geometry": g,
                    "joint": bool(joint),
                    "preserved_joint": bool(
                        joint and g["mae_mm"] <= raw["mae_mm"] + 1e-6
                    ),
                }
            )
    draws = np.random.default_rng(0).integers(488, size=(5000, 488))
    comparisons = {}
    for a, b in (
        ("group_l1_0.98", "bounded"),
        ("group_l1_0.98", "quadratic_0.98"),
        ("group_l1_0.98", "group_l1_0.05"),
        ("group_l1_0.98", "raw"),
    ):
        report = {}
        for key in ("joint", "preserved_joint", "mae_mm"):
            left, right = [metric_array(arms[method], key) for method in (a, b)]
            delta = left - right
            report[key] = {
                "mean_difference": float(delta.mean()),
                "paired_ci95": np.percentile(
                    delta[draws].mean(1), [2.5, 97.5]
                ).tolist(),
            }
        comparisons[f"{a}_minus_{b}"] = report
    with args.out.open("x") as f:
        json.dump(
            {
                "n": 488,
                "raw_joint_definition": "input independent check only",
                "arms": {k: metrics(v) for k, v in arms.items()},
                "paired": comparisons,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
