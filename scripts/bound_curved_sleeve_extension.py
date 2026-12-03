"""Bound material stretch from the printed central path and observed mounted hem displacement."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from print_paired_sleeve_pilot import HEM, MOUNTS, pattern_geometry


def central_rest(length):
    marks = []
    for l, receiver in ((200, True), (length, False)):
        seam = pattern_geometry(l, receiver)[0]
        center = seam[len(seam) // 2]
        if abs(center[0] - HEM[0]) > 1e-8 or not np.allclose(seam[:, 1], seam[::-1, 1]):
            raise ValueError("Curve no longer symmetric")
        marks.append(center)
    return float(np.linalg.norm(MOUNTS[1] - marks[0]) + np.linalg.norm(marks[1] - HEM))


def lower_bound(length, drop, depth, gap):
    rest = central_rest(length)
    chord = math.hypot(drop, depth)
    return rest, chord, max(0.0, (chord - gap) / rest - 1)


def rows(files):
    for mesh, path in zip((8, 4), files, strict=True):
        with path.open(newline="") as f:
            data = list(csv.DictReader(f))
        diagonal = [r for r in data if r["test_cap"] == r["reference_cap"]]
        if len(diagonal) != 8:
            raise ValueError("Incomplete mounted controls")
        for r in diagonal:
            length = int(r["test_cap"])
            drop = float(r["drop_mm"])
            depth = float(r["depth_mm"])
            gap = float(r["seam_gap_max_mm"])
            rest, chord, lb = lower_bound(length, drop, depth, gap)
            yield {
                "mesh_mm": mesh,
                "cap_mm": length,
                "seed": int(r["test_start"]),
                "rest_path_mm": rest,
                "projected_chord_mm": chord,
                "max_seam_gap_mm": gap,
                "extension_lower_bound": lb,
                "geometric_quality": int(r["usable_test"]),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("coarse", "fine", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = list(rows((a.coarse, a.fine)))
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, data[0])
        w.writeheader()
        w.writerows(data)
