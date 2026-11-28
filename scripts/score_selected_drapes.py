"""Follow a preselected stitch through the exported 2D pattern and the native 3D simulation."""

import argparse
import json
from itertools import islice
from pathlib import Path

from compare_visible_repairs import pair
from trace_draped_seams import directed, get_curves

from sewable.core.pattern import load_garmentcode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "records", "dataset", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    args = ap.parse_args()
    with args.records.open() as f:
        records = {r["id"].split(":")[0]: r for r in map(json.loads, islice(f, 500))}
    cases = json.loads((args.study / "selection.json").read_text())["cases"]
    results = []
    for case in cases:
        gid = case["id"]
        batch, body, sid = gid.split("__")
        key = pair(*case["seam"]["pair"])
        rows = json.loads(records[gid]["messages"][-1]["content"][0]["text"])["constraints"]
        candidates = [c for c in rows if c[0] in ("gather", "seam_equal") and pair(*c[1:3]) == key]
        if len(candidates) != 1:
            raise ValueError("Selected seam lacks a unique program reference")
        c = candidates[0]
        name = f"{sid}_specification.json"
        refpath = args.dataset / batch / body / sid / name
        original = load_garmentcode(json.loads(refpath.read_text()))
        indices = [i for i, s in enumerate(original.stitches) if pair(s.a, s.b) == key]
        if len(indices) != 1:
            raise ValueError("Non-unique native stitch")
        stitch = indices[0]
        base = args.study / "simulations"
        native = get_curves(base, sid, "native").get(stitch)
        arm_results = {}
        for arm in ("raw", "model", "length"):
            path = args.study / sid / arm / name
            p = load_garmentcode(json.loads(path.read_text()))
            if pair(p.stitches[stitch].a, p.stitches[stitch].b) != key:
                raise ValueError("Native stitch index changed during export")
            a, b = p.edge(tuple(c[1])).length(), p.edge(tuple(c[2])).length()
            residual = abs(a / (c[3] if c[0] == "gather" else 1) - b)
            sim = json.loads((base / sid / arm / "result.json").read_text())
            entry = {"seam_line_residual_mm": float(residual), "mesh_or_sim_failure": sim.get("failure")}
            curve = get_curves(base, sid, arm).get(stitch)
            if curve is not None and native is not None:
                forward, reverse = directed(curve, native), directed(native, curve)
                entry["mean_curve_distance_mm"] = (forward["mean_mm"] + reverse["mean_mm"]) / 2
                entry["absolute_arclength_error_mm"] = abs(
                    forward["source_arclength_mm"] - reverse["source_arclength_mm"]
                )
            else:
                entry["missing_curve"] = True
            arm_results[arm] = entry
        results.append(
            {"id": gid, "stitch": stitch, "type": c[0], "group": case["group"], "arms": arm_results}
        )
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
