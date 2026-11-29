"""Aggregate only a complete registered cohort, with paired garment-level uncertainty."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(folder):
    spec = json.loads((folder / "protocol.json").read_text())
    cases = spec["cases"]
    rows = []
    for case in cases:
        gid = case["id"]
        name = hashlib.sha256(gid.encode()).hexdigest()[:16] + ".json"
        row = json.loads((folder / name).read_text())
        if row["id"] != gid:
            raise ValueError("Mismatched case identity")
        rows.append(row)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incorrect case roster")
    draws = np.random.default_rng(0).integers(len(rows), size=(5000, len(rows)))
    out = {"n": len(rows), "weights": spec["weights"]}
    for view in ("clean", "damaged"):
        totals = {}
        for arm in ("raw", "geometry", "length", "generator", "program"):
            values = [r[view][arm] for r in rows]
            err = np.array([v["mae_mm"] for v in values])
            reference = np.array([r[view]["geometry"]["mae_mm"] for r in rows])
            totals[arm] = {
                "mean_mae_mm": float(err.mean()),
                "mae_minus_geometry_mm": float((err - reference).mean()),
                "mae_minus_geometry_ci": np.quantile(
                    (err - reference)[draws].mean(axis=1), [0.025, 0.975]
                ).tolist(),
                "both_targets_no_new_failures": sum(
                    v["targets_pass"] and not v["lost_valid_seams"] for v in values
                ),
                "whole_program": sum(v["whole_program_pass"] for v in values),
                "lost_valid_seams": sum(v["lost_valid_seams"] for v in values),
                "unchanged_points_displaced_over_1mm": sum(
                    v["unchanged_now_over_1mm"] for v in values
                ),
                "unchanged_points": sum(
                    v["points"] - v["changed_input_points"] for v in values
                ),
                "degenerate_fallbacks": sum(v.get("degenerate", False) for v in values),
            }
            if view == "damaged":
                totals[arm]["joint"] = sum(v["joint"] for v in values)
                totals[arm]["edit_failures"] = sum("edit_failure" in v for v in values)
        out[view] = totals
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    record_json(args.out, summarize(args.folder))
