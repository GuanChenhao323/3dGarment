"""Trace translation and centered upper-seam shape before and after cloth dynamics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cuff_seam_placement import arc_center
from drape_staged_cuff_edits import seams
from score_released_routed_seams import curve_distance
from test_frozen_seam_memory import sha
from trace_draped_seams import extract_curves


def curves(directory, arm):
    path, = (directory / "inputs" / arm).glob("*_specification.json")
    if sha(path) != json.loads((directory / arm / "inputs.json").read_bytes())["spec"]:
        raise ValueError("Changed simulator input")
    sid = path.name.removesuffix("_specification.json")
    lines = extract_curves(directory / arm / sid, sid, include_rest=True)
    return {key: lines[i] for key, i in seams(json.loads(path.read_bytes())).items() if key[2] == "upper"}


def trace(root):
    with (root / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    for rank in json.loads((root / "protocol.json").read_bytes())["ranks"]:
        scores = [r for r in rows if r["rank"] == str(rank) and r["seam"] == "upper" and not r["failure"]]
        folder = root / str(rank)
        cache = {arm: curves(folder, arm) for arm in {r["arm"] for r in scores}}
        for row in scores:
            key = (row["side"], row["half"], "upper")
            a, b = (cache[row[k]][key] for k in ("arm", "reference"))
            for phase, (x, y) in zip(("initial", "final"), zip(a, b, strict=True), strict=True):
                c, d = arc_center(x), arc_center(y)
                distance = curve_distance(x, y)
                if phase == "final" and abs(distance - float(row["curve_mm"])) > 1e-6:
                    raise ValueError("Final curve does not replay")
                yield {**{k:row[k] for k in ("rank","arm","reference","side","half")}, "phase":phase,
                       "curve_mm":distance,"center_mm":np.linalg.norm(c-d),"centered_mm":curve_distance(x-c,y-d)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(trace(args.root))
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
