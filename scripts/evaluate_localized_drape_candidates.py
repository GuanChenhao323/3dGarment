"""Measure whether localized solvers add usable repair geometries to the bounded candidate set."""

import argparse
import json
from pathlib import Path

from evaluate_visual_repair_selection import checks
from score_drape_cohort import paired
from trace_sparse_repairs import by_id


def study_rows(study, ids):
    rows = json.loads((study / "metrics.json").read_text())["cases"]
    if (
        ids != [r["id"] for r in rows]
        or ids != (study / "ids.txt").read_text().splitlines()
    ):
        raise ValueError(
            "The drape studies must have the same 36 garments in the same order"
        )
    return rows


def analyze(rows, options):
    gains = {}
    common = [r for r in rows if all(r[k]["surface_mm"] is not None for k in options)]
    for label, menu in [
        ("bounded", ["raw", "bounded", "length"]),
        ("plus_uniform", ["raw", "bounded", "length", "uniform"]),
        ("plus_calibrated", ["raw", "bounded", "length", "calibrated"]),
        ("all", options),
    ]:
        selected, oracle, joint, reference = [], [], [], []
        for r in common:
            admissible = [r[k] for k in menu if r[k]["model_pass"]]
            selected.append(admissible[0] if admissible else r["raw"])
            valid = [r[k] for k in menu if r[k]["program_pass"]]
            oracle.append(bool(valid))
            joint.append(
                any(c["surface_mm"] <= r["raw"]["surface_mm"] + 1e-6 for c in valid)
            )
            reference.append(r["raw"]["surface_mm"])
        gains[label] = {
            "roster": len(rows),
            "paired": len(common),
            "any_program_pass": sum(oracle),
            "any_joint_pass": sum(joint),
            "selected_program_pass": sum(c["program_pass"] for c in selected),
            "selected_joint_pass": sum(
                c["program_pass"] and c["surface_mm"] <= x + 1e-6
                for c, x in zip(selected, reference, strict=True)
            ),
            "selected_surface_vs_raw": paired(
                [c["surface_mm"] for c in selected], reference
            ),
        }
    return gains


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("bounded", "uniform", "calibrated", "records", "predictions", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    args = ap.parse_args()
    ids = (args.bounded / "ids.txt").read_text().splitlines()
    if len(ids) != 36 or len(set(ids)) != 36:
        raise ValueError("Expected 36 distinct original garments")
    studies = {k: getattr(args, k) for k in ("bounded", "uniform", "calibrated")}
    metrics = {k: study_rows(path, ids) for k, path in studies.items()}
    records, predictions = by_id(args.records, 500), by_id(args.predictions)
    cases = []
    for i, gid in enumerate(ids):
        key = gid + ":geo2con"
        result = {"id": gid}
        for k, path in studies.items():
            decisions = checks(path, records[key], predictions[key])
            for arm, name in [("raw", "raw"), ("length", "length"), ("model", k)]:
                stats = metrics[k][i]["arms"][arm]
                current = {
                    **decisions[arm],
                    "surface_mm": stats.get("surface_mm"),
                    "failure": stats["failure"],
                }
                if name in result and result[name] != current:
                    raise ValueError("A shared comparator geometry or outcome changed")
                result[name] = current
        cases.append(result)
    options = ["raw", "bounded", "length", "uniform", "calibrated"]
    result = {
        "all_36": analyze(cases, options),
        "post_camera_pilot_33": analyze(cases[3:], options),
        "surface_coverage": {
            k: sum(r[k]["surface_mm"] is not None for r in cases) for k in options
        },
        "cases": cases,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
