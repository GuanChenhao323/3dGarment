"""Test how much discrepancy between an exact program redraft and a release survives panel registration."""

import argparse
import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from archived_sleeve_ratio import joins
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from scipy.spatial.distance import pdist
from test_paired_release_grading import comparable
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def diagnose(p, t, name):
    x, y = p.panels[name], t.panels[name]
    a, b = x.vertices, y.vertices
    cx, cy = a.mean(axis=0), b.mean(axis=0)
    u, _, v = np.linalg.svd((a - cx).T @ (b - cy))
    u[:, -1] *= np.sign(np.linalg.det(u @ v))
    rot = u @ v
    aligned = copy.deepcopy(x)
    aligned.vertices[:] = (a - cx) @ rot + cy
    for e in aligned.edges:
        for j in range(1, len(e.pts) - 1):
            e.pts[j] = (e.pts[j] - cx) @ rot + cy
    aligned.sync_edges()
    dest = replace(t, panels={name: y})

    def contour(panel):
        return contour_bounds(replace(p, panels={name: panel}), dest)

    raw, fitted = contour(x), contour(aligned)
    arc_deltas = [
        abs(e.length() - f.length()) for e, f in zip(x.edges, y.edges, strict=True)
    ]
    return {
        "panel": name,
        "raw_lower_mm": raw["low"],
        "raw_upper_mm": raw["high"],
        "fitted_lower_mm": fitted["low"],
        "fitted_upper_mm": fitted["high"],
        "any_rigid_lower_mm": float(abs(pdist(a) - pdist(b)).max() / 2),
        "max_edge_length_difference_mm": max(arc_deltas),
        "edge_with_max_difference": int(np.argmax(arc_deltas)),
        "rotation_deg": float(np.degrees(np.arctan2(rot[0, 1], rot[0, 0]))),
        "centroid_shift_mm": float(np.linalg.norm(cx - cy)),
    }


def run(a):
    reg = a.paired / "registration.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(reg),
            "code": digest(Path(__file__)),
            "reference": "individually sized published release; privileged target alignment, no reflection or scaling",
        },
    )
    rows = []
    for n, c in enumerate(read(reg)["cases"], 1):
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        spec = folder / (folder.name + "_specification.json")
        if (
            digest(spec) != c["spec"]
            or digest(folder / (folder.name + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Registered target changed")
        p = load_garmentcode(native_spec(gid, folder, c["truth"]))
        t = load_garmentcode(read(spec))
        if not comparable(p, t):
            rows.append({"rank": n, "status": "different_topology"})
            continue
        for name in sorted({s[0] for s, _ in joins(t)[1].values()}):
            rows.append(dict(rank=n, status="scored", **diagnose(p, t, name)))
    names = tuple(dict.fromkeys(k for row in rows for k in row))
    save(a.out / "scores.csv", [{k: row.get(k) for k in names} for row in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
