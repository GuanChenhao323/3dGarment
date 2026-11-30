"""Attribute already-selected camera patches to panels without changing any prediction."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import pyrender

from diana_visible_patch import OFFSETS, SEEDS
from drape_diana_bodice import assemble
from score_diana_visible_edits import SIZE, camera, render


def labels_at(renderer, scene, mesh, vertices, points):
    panel_depth = np.stack([render(renderer, scene, vertices, mesh.faces[mesh.face_panel == p])
                            for p in range(4)])
    whole = render(renderer, scene, vertices, mesh.faces)
    panel_depth[panel_depth == 0] = np.inf
    labels = panel_depth.argmin(axis=0)
    sorted_z = np.partition(panel_depth, 1, axis=0)
    front, second = sorted_z[0], sorted_z[1]
    valid = (whole > 0) & (np.abs(front - whole) <= .1) & (second > front + .05)
    labels[~valid] = 4
    result = {}
    for y, x in points:
        observed = []
        for dy, dx in OFFSETS:
            patch = labels[y+dy-3:y+dy+4, x+dx-3:x+dx+4]
            counts = np.bincount(patch.ravel(), minlength=5)
            p = int(np.argmax(counts[:4]))
            observed.append(mesh.panel_names[p] if counts[p] >= 40 else "mixed")
        result[y, x] = observed
    return result


def run(root):
    mesh = assemble(json.loads((root/"input.json").read_text()), 1)[0]("source")
    center = (mesh.x.min(axis=0) + mesh.x.max(axis=0)) / 2000
    patches = json.loads((root/"visible_edit_patches.json").read_text())
    out = []
    renderer = pyrender.OffscreenRenderer(SIZE, SIZE)
    try:
        for epoch in ("xyz", "late_xyz"):
            rows = [dict(r, view=v) for v in ("front", "side") for r in patches[f"{v}_{epoch}"]
                    if r["rule"] == "interval" and r["quantum"] == 5]
            for seed in SEEDS:
                byseed = [r for r in rows if r["seed"] == seed]
                view = max(byseed, key=lambda r: r["reference_score"])["view"]
                trial = [r for r in byseed if r["view"] == view]
                point = tuple(trial[0]["center_yx"])
                assert all(tuple(r["center_yx"]) == point for r in trial)
                scene, _ = camera(center, view == "side")
                labels = {}
                for s in SEEDS:
                    names = ("targetA", "targetB")
                    if s == seed:
                        names += ("decodedA", "decodedB", "geometryOnly")
                    for name in names:
                        with np.load(root/"free-ccd-local"/f"{name}-{s}.npz") as z:
                            labels[name, s] = labels_at(renderer, scene, mesh, z[epoch]/1000, [point])[point]
                expected = {}
                for tag in "AB":
                    support = {label for s in SEEDS if s != seed for label in labels["target"+tag, s]}
                    expected[tag] = support.pop() if len(support) == 1 else "mixed"
                for r in trial:
                    tag = r["history"]
                    names = dict(native="target"+tag, decoded="decoded"+tag, common="geometryOnly",
                                 swapped="decoded"+("B" if tag=="A" else "A"))
                    obs = labels[names[r["query"]], seed][0]
                    ref = expected[tag]
                    attribution = ("unresolved" if "mixed" in (ref, obs) else
                                   "same" if ref == obs else "different")
                    out.append(dict(body=root.name, epoch=epoch, seed=seed, view=view, y=point[0],
                                    x=point[1], history=tag, query=r["query"], refA=expected["A"],
                                    refB=expected["B"], observed=obs, attribution=attribution,
                                    available=int(r["available"]), hit=int(r["hit"]),
                                    stable=int(r["stable"]), gap_mm=r["reference_gap"]))
    finally:
        renderer.delete()
    with (root/"camera_patch_panels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(root.name, len(out), dict(Counter(r["attribution"] for r in out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
