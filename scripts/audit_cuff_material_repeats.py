"""Trace the same material vertices through two cloth runs with identical native input."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from drape_staged_cuff_edits import seams
from test_frozen_seam_memory import sha
from trace_draped_seams import read_obj


def load_run(folder, arm, path):
    run = folder / arm
    record = json.loads((run / "drape.json").read_bytes())
    mesh = Path(record["final_mesh"])
    sid = path.name.removesuffix("_specification.json")
    directory = mesh.parent
    initial, faces = read_obj(directory / (sid + "_boxmesh.obj"))
    final, last = read_obj(directory / (sid + "_sim.obj"))
    labels = (directory / (sid + "_sim_segmentation.txt")).read_text().splitlines()
    if (
        not np.array_equal(faces, last)
        or len(final) != len(labels)
        or len(initial) != len(final)
    ):
        raise ValueError("Material correspondence changed within run")
    backend = [
        line.split()[2].rstrip(",")
        for line in (run / "solver.log").read_text().splitlines()
        if line.startswith("Native backend ")
    ]
    if not backend:
        raise ValueError("Missing device provenance")
    return initial, faces, final, labels, record, backend[-1]


def run(root, rank):
    folder = root / str(rank)
    files = [
        next((folder / "inputs" / arm).glob("*_specification.json"))
        for arm in ("repeat", "repeat2", "fixed", "gap_only", "repair_gap")
    ]
    records = {}
    for a, b in combinations(files, 2):
        if sha(a) != sha(b):
            continue
        for f in (a, b):
            if f not in records:
                records[f] = load_run(folder, f.parent.name, f)
        x, fx, y, labels, r, gpu = records[a]
        u, fu, v, labels2, s, gpu2 = records[b]
        if not np.array_equal(fx, fu) or not np.array_equal(x, u) or labels != labels2:
            raise ValueError(
                "Repeated paper generated a different initial material mesh"
            )
        joins = seams(json.loads(a.read_bytes()))
        regions = {"all": np.arange(len(y))}
        for group in ("upper", "lower"):
            tags = {f"stitch_{i}" for k, i in joins.items() if k[2] == group}
            ids = [
                i
                for i, line in enumerate(labels)
                if tags.intersection(line.strip().split(","))
            ]
            if ids:
                regions[group] = ids
        for region, idx in regions.items():
            delta = np.linalg.norm(y[idx] - v[idx], axis=1)
            yield {
                "rank": rank,
                "a": a.parent.name,
                "b": b.parent.name,
                "region": region,
                "vertices": len(idx),
                "same_backend": int(gpu == gpu2),
                "frame_a": r["frame"],
                "frame_b": s["frame"],
                "mean_mm": np.mean(delta),
                "median_mm": np.median(delta),
                "p95_mm": np.quantile(delta, 0.95),
                "max_mm": np.max(delta),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("ranks", nargs="+", type=int, choices=(1, 3))
    a = p.parse_args()
    rows = [r for rank in a.ranks for r in run(a.root, rank)]
    with a.output.open("x", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
