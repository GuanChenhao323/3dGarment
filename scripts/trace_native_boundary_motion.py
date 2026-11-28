"""Join native drape error to repair motion on both sides of each targeted stitch."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from native_stitch_indices import load_indexed_native
from score_drape_cohort import paired
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def points(pat, key):
    return np.array(
        [pat.edge(edge).point(t) for edge in key for t in np.linspace(0, 1, 11)]
    )


def displacement(a, b):
    return np.linalg.norm(a - b, axis=1)


def case(cohort, designs, clean, entries):
    sid = cohort["id"].split("__")[-1]
    refs = [(s["native_stitch"], s["group"], s["arms"]) for s in cohort["seams"]]
    path = designs / sid
    pats = {
        arm: load_indexed_native(
            path / arm / (sid + "_specification.json"), derive_flip=False
        )
        for arm in ("raw", "model", "length")
    }
    clean_pat, _, issues = text_to_pattern(
        clean["messages"][-1]["content"][0]["text"],
        geometry_text=clean["geometry_text"],
    )
    if schema_violations(issues):
        raise ValueError("Invalid clean pattern")
    rows = []
    for index, group, arms in refs:
        ids = [pair(indexed[index].a, indexed[index].b) for _, indexed in pats.values()]
        if len(set(ids)) != 1:
            raise ValueError("Native edge mapping changed")
        key = ids[0]
        xy = {arm: points(p, key) for arm, (p, _) in pats.items()}
        ref = points(clean_pat, key)
        for comp in ("raw", "length"):
            r = entries[cohort["id"], index, comp]
            delta = displacement(xy["model"], xy[comp])
            abs_model = displacement(xy["model"], ref)
            abs_comp = displacement(xy[comp], ref)
            row = {
                **r,
                "max_2d_motion_mm": float(delta.max()),
                "mean_2d_motion_mm": float(delta.mean()),
                "raw_to_clean_max_mm": float(displacement(xy["raw"], ref).max()),
                "model_minus_comparator_2d_boundary_mae_mm": float(
                    (abs_model - abs_comp).mean()
                ),
            }
            if group != r["group"] or ("position_mm" in r) != (
                "model" in arms and comp in arms
            ):
                raise ValueError("Inconsistent seam trace")
            rows.append(row)
    return rows


def report(rows):
    out = {}
    subsets = {
        "all": lambda r: True,
        "unchanged": lambda r: r["max_2d_motion_mm"] <= 1e-5,
        "submillimeter": lambda r: 1e-5 < r["max_2d_motion_mm"] <= 1,
        "over_1mm": lambda r: r["max_2d_motion_mm"] > 1,
        "raw_undisturbed": lambda r: r["raw_to_clean_max_mm"] <= 1e-5,
    }
    for comp in ("raw", "length"):
        for group in ("initially_passing_gather", "initially_failing_injected_equal"):
            selected = [
                r for r in rows if r["group"] == group and r["comparator"] == comp
            ]
            for label, keep in subsets.items():
                cohort = [r for r in selected if keep(r)]
                usable = [r for r in cohort if "position_mm" in r]
                grouped = defaultdict(list)
                for r in usable:
                    grouped[r["id"]].append(r)
                values = {}
                for field in (
                    "position_mm",
                    "arc_error_mm",
                    "model_minus_comparator_2d_boundary_mae_mm",
                ):
                    diffs = [
                        float(np.mean([r[field] for r in cases]))
                        for cases in grouped.values()
                    ]
                    values[field] = paired(diffs, np.zeros(len(diffs)))
                out[f"{comp}/{group}/{label}"] = {
                    "eligible_seams": len(cohort),
                    "paired_seams": len(usable),
                    "improved_position": sum(r["position_mm"] < -1e-6 for r in usable),
                    "worsened_position": sum(r["position_mm"] > 1e-6 for r in usable),
                    "geometry_changed_and_position_worse": sum(
                        r["max_2d_motion_mm"] > 1e-5 and r["position_mm"] > 1e-6
                        for r in usable
                    ),
                    "paired_by_garment": values,
                }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "clean", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    metrics = json.loads((a.study / "metrics.json").read_text())["cases"]
    trace = json.loads((a.study / "transfer.json").read_text())["seams"]
    ids = (a.study / "ids.txt").read_text().splitlines()
    if len(set(ids)) != 36 or [c["id"] for c in metrics] != ids:
        raise ValueError("Unexpected study roster")
    entries = {(r["id"], r["native_stitch"], r["comparator"]): r for r in trace}
    clean = by_id(a.clean, 500)
    rows = [
        r
        for c in metrics
        for r in case(c, a.study, clean[c["id"] + ":geo2con"], entries)
    ]
    if len(rows) != len(entries) or len(rows) != len(trace):
        raise ValueError("Expected exactly one row per traced comparison")
    with a.out.open("x") as f:
        json.dump({"seams": rows, "summary": report(rows)}, f, indent=2)


if __name__ == "__main__":
    main()
