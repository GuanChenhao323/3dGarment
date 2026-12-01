"""Measure repeat-to-repeat cloth drift and method differences on completed cuff drapes."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from compare_drape_surfaces import directed, read_surface
from drape_staged_cuff_edits import seams
from score_released_routed_seams import curve_distance
from test_frozen_seam_memory import sha
from trace_draped_seams import extract_curves


def measure(root, rank):
    result = {}
    for arm in ("repeat", "repeat2", "fixed", "gap_only", "repair_gap"):
        directory = root / str(rank)
        paths = list((directory / "inputs" / arm).glob("*_specification.json"))
        if len(paths) != 1:
            raise ValueError(f"Missing unique input for {rank}/{arm}")
        path = paths[0]
        checksum = sha(path)
        stored = json.loads((directory / arm / "inputs.json").read_bytes())
        if checksum != stored["spec"]:
            raise ValueError("Saved solver input changed")
        sid = path.name.removesuffix("_specification.json")
        spec = json.loads(path.read_bytes())
        summary = json.loads((directory / arm / "drape.json").read_bytes())
        mesh = Path(summary["final_mesh"])
        if mesh.parent.parent.resolve() != (directory / arm).resolve():
            raise ValueError("Mesh belongs to another run")
        lines = extract_curves(mesh.parent, sid)
        clean = (
            summary["static"]
            and summary["body_collisions"] == summary["self_collisions"] == 0
        )
        result[arm] = (
            checksum,
            read_surface(mesh, 10),
            {k: lines.get(i) for k, i in seams(spec).items()},
            clean,
        )
    if result["repeat"][0] != result["repeat2"][0]:
        raise ValueError("Native target is different between repeats")
    for a, b in combinations(result, 2):
        h, x, line_x, c = result[a]
        j, y, line_y, d = result[b]
        if set(line_x) != set(line_y):
            raise ValueError("Seam topology changed")
        surf = (
            directed(x, y, 4096, 323)["mean_mm"] + directed(y, x, 4096, 324)["mean_mm"]
        ) / 2
        for side in ("left", "right"):
            for group in ("upper", "lower"):
                keys = [k for k in line_x if k[0] == side and k[2] == group]
                vals = [
                    curve_distance(line_x[k], line_y[k])
                    for k in keys
                    if line_x[k] is not None and line_y[k] is not None
                ]
                yield {
                    "rank": rank,
                    "a": a,
                    "b": b,
                    "identical_input": int(h == j),
                    "both_static_contact_free": int(c and d),
                    "side": side,
                    "group": group,
                    "expected": len(keys),
                    "tracked": len(vals),
                    "curve_mm": mean(vals) if vals and len(vals) == len(keys) else "",
                    "surface_mm": surf,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ranks", nargs="+", type=int, choices=(1, 3))
    args = parser.parse_args()
    rows = [r for rank in args.ranks for r in measure(args.root, rank)]
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
