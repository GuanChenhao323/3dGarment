"""Evaluate the outcome-blind paired drape cohort, retaining failures and curve coverage."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from native_stitch_indices import load_indexed_native
from trace_draped_seams import directed, get_curves
from trace_sparse_repairs import by_id

ARMS = ("native", "raw", "model", "length")


def paired(model, comparator):
    delta = np.asarray(model) - np.asarray(comparator)
    if not len(delta):
        return {"paired_garments": 0}
    draws = np.random.default_rng(0).integers(len(delta), size=(5000, len(delta)))
    return {
        "paired_garments": len(delta),
        "lower_model_error": int(np.sum(delta < 0)),
        "equal": int(np.sum(delta == 0)),
        "higher_model_error": int(np.sum(delta > 0)),
        "mean_model_minus_comparator_mm": float(delta.mean()),
        "paired_ci95_mm": np.percentile(
            delta[draws].mean(axis=1), [2.5, 97.5]
        ).tolist(),
    }


def analyze_case(study, dataset, gid, trace, methods=ARMS, groups=None):
    batch, body, sid = gid.split("__")
    base = study / "simulations"
    native = dataset / batch / body / sid / f"{sid}_specification.json"
    _, indexed = load_indexed_native(native)
    if groups is None:
        groups = {}
        for s in trace["seams"]:
            if s["truth"] == "gather" and s["before_status"] == "pass":
                groups[pair(*s["pair"])] = "initially_passing_gather"
            elif (
                s["truth"] == "seam_equal"
                and s["injected"]
                and s["before_status"] == "fail"
            ):
                groups[pair(*s["pair"])] = "initially_failing_injected_equal"
    arms, curves = {}, {}
    for arm in methods:
        result = json.loads((base / sid / arm / "result.json").read_text())
        if (result["protocol"]["id"], result["protocol"]["arm"]) != (gid, arm):
            raise ValueError("Drape record disagrees with the selection")
        stats = {
            "failure": result.get("failure"),
            "same_geometry_as": result.get("same_geometry_as"),
        }
        if drape := result.get("drape"):
            stats.update(
                {k: drape[k] for k in ("static", "body_collisions", "self_collisions")}
            )
        if distance := result.get("distance"):
            stats["surface_mm"] = (
                distance["candidate_to_reference"]["mean_mm"]
                + distance["reference_to_candidate"]["mean_mm"]
            ) / 2
        arms[arm] = stats
        alias = result.get("same_geometry_as")
        curves[arm] = curves[alias] if alias else get_curves(base, sid, arm)
    seen, seams = set(), []
    for i, stitch in indexed.items():
        key = pair(stitch.a, stitch.b)
        if key not in groups:
            continue
        if key in seen:
            raise ValueError("Repeated native stitch")
        seen.add(key)
        ref = curves["native"].get(i)
        record = {"native_stitch": i, "group": groups[key], "arms": {}}
        for arm in methods[1:]:
            curve = curves[arm].get(i)
            if ref is None or curve is None:
                continue
            a, b = directed(curve, ref), directed(ref, curve)
            record["arms"][arm] = {
                "position_mm": (a["mean_mm"] + b["mean_mm"]) / 2,
                "arc_error_mm": abs(
                    a["source_arclength_mm"] - b["source_arclength_mm"]
                ),
            }
        seams.append(record)
    if seen != set(groups):
        raise ValueError("Exported garment lacks a targeted input stitch")
    return {"id": gid, "arms": arms, "seams": seams}


def summarize(
    cases,
    methods=ARMS,
    groups=("initially_passing_gather", "initially_failing_injected_equal"),
):
    out = {"garments": len(cases), "arms": {}, "paired": {}}
    _, raw, model, alternative = methods
    for arm in methods:
        values = [r["arms"][arm] for r in cases]
        out["arms"][arm] = {
            "failures": dict(Counter(r["failure"] for r in values if r["failure"])),
            "surface_evaluable": sum("surface_mm" in r for r in values),
            "static": sum(r.get("static") is True for r in values),
            "body_collision_positive": sum(
                r.get("body_collisions", 0) > 0 for r in values
            ),
            "self_collision_positive": sum(
                r.get("self_collisions", 0) > 0 for r in values
            ),
        }
    for comp in (raw, alternative):
        rows = [
            r["arms"]
            for r in cases
            if all("surface_mm" in r["arms"][a] for a in (model, comp))
        ]
        comparisons = {
            "surface": paired(
                [r[model]["surface_mm"] for r in rows],
                [r[comp]["surface_mm"] for r in rows],
            )
        }
        for group in groups:
            targets = [[s for s in r["seams"] if s["group"] == group] for r in cases]
            matches = [
                [s for s in group_rows if all(a in s["arms"] for a in (model, comp))]
                for group_rows in targets
            ]
            stats = {
                "target_seams": sum(map(len, targets)),
                "paired_seams": sum(map(len, matches)),
            }
            for metric in ("position_mm", "arc_error_mm"):
                means = [
                    [
                        np.mean([s["arms"][a][metric] for s in rs])
                        for rs in matches
                        if rs
                    ]
                    for a in (model, comp)
                ]
                stats[metric] = paired(*means)
            comparisons[group] = stats
        out["paired"][comp] = comparisons
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "dataset", "trace", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    selection = json.loads((args.study / "selection.json").read_text())
    ids = [r["id"] for r in selection["cases"]]
    if (
        len(set(ids)) != 36
        or len(ids) != 36
        or selection["eligible"] != 500
        or any(r["group"] != "uniform_frozen_sparse" for r in selection["cases"])
        or ids != (args.study / "ids.txt").read_text().splitlines()
    ):
        raise ValueError("Incomplete or incompatible prospective cohort")
    traces = by_id(args.trace)
    rows = [
        analyze_case(args.study, args.dataset, gid, traces[gid + ":geo2con"])
        for gid in ids
    ]
    with args.out.open("x") as f:
        json.dump({"summary": summarize(rows), "cases": rows}, f, indent=2)


if __name__ == "__main__":
    main()
