"""Test endpoint-only actions on native intermediate sleeve-cap histories."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def keys(ratios):
    return {f"{r:.2f}/{a}/{b}" for r, a, b in product(ratios, range(2), range(2))}


def run(root):
    targets = (1.0, 1.2)
    interior = (1.05, 1.10, 1.15)
    paths = {p.name: p for p in (root / "field_endpoints").glob("rand*.json")}
    held = sorted((root / "field_interior_replay").glob("rand*.json"))
    held_ids = {p.name for p in held}
    if len(paths) != 12 or len(held_ids) != 4 or not held_ids <= paths.keys():
        raise ValueError("Different endpoint calibration or interior cohort")
    samples = {r: [] for r in targets}
    for name in sorted(paths.keys() - held_ids):
        rows = read(paths[name])["predictions"]
        if set(rows) != keys(targets):
            raise ValueError("Incomplete calibration")
        for key, row in rows.items():
            samples[float(key.split("/")[0])].append(row["projected"])
    bounds = {r: (min(v), max(v)) for r, v in samples.items()}
    for rank, p in enumerate(held, 1):
        truth = read(p)
        actions = read(root / "continuous_fullness_edits" / p.name)
        calibrated = root / "calibrated_interior_replay" / p.name
        if (
            actions["id"] != truth["id"]
            or hashlib.sha256(calibrated.read_bytes()).hexdigest()
            != actions["predictions"]
        ):
            raise ValueError("Different executed CAD inputs")
        rows = truth["predictions"]
        if set(rows) != keys(targets + interior):
            raise ValueError("Incomplete test")
        for key, row in sorted(rows.items()):
            ratio, obs, candidate = key.split("/")
            ratio = float(ratio)
            x = row["projected"]
            nearest = row["nearest"]
            compatible = [r for r, (lo, hi) in bounds.items() if lo <= x <= hi]
            accept = len(compatible) == 1 and compatible[0] == nearest
            cad = actions["rows"].get(key)
            if ratio in interior and any(
                cad[m]["estimated"] != row[m] for m in ("nearest", "projected")
            ):
                raise ValueError("Different executed measurement")
            yield {
                "design": rank,
                "ratio": ratio,
                "observation": obs,
                "candidate": candidate,
                "projected": x,
                "nearest": nearest,
                "compatible": len(compatible),
                "accepted": int(accept),
                "plain_lo": bounds[1][0],
                "plain_hi": bounds[1][1],
                "gather_lo": bounds[1.2][0],
                "gather_hi": bounds[1.2][1],
                "nearest_joint": int(cad["nearest"]["joint"]) if cad else "",
                "projected_joint": int(cad["projected"]["joint"]) if cad else "",
                "supplied_joint": int(cad["supplied"]["joint"]) if cad else "",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = list(run(a.root))
    with a.out.open("x", newline="") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)
