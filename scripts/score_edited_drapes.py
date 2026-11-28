"""Trace the same gather through paired zero- and five-millimeter edits and drape."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from run_paired_drape import EDIT_ARMS, EDIT_METHODS
from score_drape_cohort import paired
from trace_draped_seams import directed, get_curves


def geometry(curve):
    segments = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    if not np.all(np.isfinite(segments)) or segments.sum() <= 0:
        raise ValueError("Invalid target seam polyline")
    midpoints = (curve[1:] + curve[:-1]) / 2
    return float(segments.sum()), np.average(midpoints, axis=0, weights=segments)


def distance(a, b):
    return (directed(a, b)["mean_mm"] + directed(b, a)["mean_mm"]) / 2


def case(study, gid):
    sid = gid.split("__")[-1]
    base = study / "simulations"
    curves, records = {}, {}
    stitch = None
    for arm in EDIT_ARMS:
        r = json.loads((base / sid / arm / "result.json").read_text())
        meta = r["export"]
        if (
            r["protocol"]["id"] != gid
            or r["protocol"]["arm"] != arm
            or meta["id"] != gid
        ):
            raise ValueError("Mismatched simulation arm")
        if stitch is None:
            stitch = meta["stitch"]
        if stitch != meta["stitch"] or arm != f"{meta['method']}_{meta['delta_mm']}":
            raise ValueError("The edited stitch or edit request differs across arms")
        alias = r.get("same_geometry_as")
        curves[arm] = curves[alias] if alias else get_curves(base, sid, arm).get(stitch)
        records[arm] = {
            "failure": r.get("failure"),
            "curve": curves[arm] is not None,
            "edit_accepted": meta["edit_accepted"],
            "repair_then_edit": meta["repair_then_edit"],
            "static": r.get("drape", {}).get("static"),
            "same_geometry_as": alias,
        }
    result = {"id": gid, "native_stitch": stitch, "trials": records, "methods": {}}
    ref0, ref5 = curves["reference_0"], curves["reference_5"]
    if ref0 is None or ref5 is None:
        return result
    l0, x0 = geometry(ref0)
    l5, x5 = geometry(ref5)
    change_arc, change_position = l5 - l0, x5 - x0
    result["reference_response"] = {
        "arc_delta_mm": change_arc,
        "centroid_delta_mm": change_position.tolist(),
        "curve_distance_mm": distance(ref0, ref5),
    }
    for method in EDIT_METHODS[1:]:
        start, end = curves[method + "_0"], curves[method + "_5"]
        if start is None or end is None:
            continue
        a, x = geometry(start)
        b, y = geometry(end)
        result["methods"][method] = {
            "arc_response_error_mm": abs((b - a) - change_arc),
            "centroid_response_error_mm": float(
                np.linalg.norm((y - x) - change_position)
            ),
            "curve_error_after_mm": distance(end, ref5),
            "curve_error_without_edit_mm": distance(start, ref5),
            "arc_delta_mm": b - a,
            "repair_then_edit": records[method + "_5"]["repair_then_edit"],
        }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads((args.study / "selection.json").read_text())
    ids = (args.study / "ids.txt").read_text().splitlines()
    if len(set(ids)) != 12 or ids != [r.split(":")[0] for r in manifest["selected"]]:
        raise ValueError("Incomplete edit cohort")
    rows = [case(args.study, gid) for gid in ids]
    summary = {
        "n": len(rows),
        "reference_curve_pairs": sum("reference_response" in r for r in rows),
        "methods": {},
        "paired": {},
    }
    for m in EDIT_METHODS[1:]:
        items = [r["methods"][m] for r in rows if m in r["methods"]]
        summary["methods"][m] = {
            "paired_curves_with_reference": len(items),
            "two_dimensional_chain_passes": sum(
                bool(r["trials"][m + "_5"]["repair_then_edit"]) for r in rows
            ),
            "closer_after_edit_than_own_zero_control": sum(
                v["curve_error_after_mm"] < v["curve_error_without_edit_mm"]
                for v in items
            ),
            "mesh_or_sim_failures": dict(
                Counter(
                    r["trials"][f"{m}_{delta}"]["failure"]
                    for r in rows
                    for delta in (0, 5)
                    if r["trials"][f"{m}_{delta}"]["failure"]
                )
            ),
        }
    for a, b in (
        ("model_localized", "length_localized"),
        ("model_bounded", "length_bounded"),
        ("model_localized", "model_bounded"),
    ):
        common = [r["methods"] for r in rows if a in r["methods"] and b in r["methods"]]
        summary["paired"][a + "_minus_" + b] = {
            k: paired([r[a][k] for r in common], [r[b][k] for r in common])
            for k in (
                "arc_response_error_mm",
                "centroid_response_error_mm",
                "curve_error_after_mm",
            )
        }
    with args.out.open("x") as f:
        json.dump({"summary": summary, "cases": rows}, f, indent=2)


if __name__ == "__main__":
    main()
