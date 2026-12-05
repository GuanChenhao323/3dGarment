"""Compare preflight and meshing curves on the right-front panel of a flagged native case."""

import argparse
import itertools
from functools import cache
from pathlib import Path

import numpy as np
from assemble_routed_seam_memory import BoxMesh
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from scipy.optimize import minimize_scalar
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def proper(curves):
    count = 0
    for a, b in itertools.combinations(curves, 2):
        for t, u in a.intersect(b):
            if not (1e-8 < t < 1 - 1e-8 and 1e-8 < u < 1 - 1e-8):
                continue
            va, vb = a.derivative(t), b.derivative(u)
            if abs(np.imag(np.conj(va) * vb)) > 1e-7 * abs(va) * abs(vb):
                count += 1
    return count


def nearest(points, curve):
    ts = np.linspace(0, 1, 129)
    samples = np.array([curve.point(t) for t in ts])
    ds = []
    for p in points:
        z = complex(*p)
        i = int(np.argmin(abs(samples - z)))
        lo, hi = ts[max(0, i - 1)], ts[min(len(ts) - 1, i + 1)]
        v = minimize_scalar(
            lambda t, point=z: abs(curve.point(t) - point) ** 2,
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-13},
        )
        ds.append(min(abs(samples[i] - z), np.sqrt(v.fun)))
    return max(ds)


def check(folder, scale):
    (path,) = folder.glob("*_specification.json")
    doc = read(path)
    mesh = BoxMesh(str(path), scale)
    mesh.load()
    name = "right_sleeve_f"
    raw = mesh.pattern["panels"][name]
    material = mesh.panels[name]
    panel = load_garmentcode(doc).panels[name]
    units = 1000 / doc["properties"]["units_in_meter"]
    pre = [mesh._edge_as_curve(np.asarray(raw["vertices"]), e) for e in raw["edges"]]
    real = [e.curve for e in material.edges]
    numerical = []
    warning = []
    sampled = []
    for i, (a, b) in enumerate(zip(real, pre, strict=True)):
        g = (
            panel.edges[-1 - i].reversed()
            if panel.meta.get("reversed", False)
            else panel.edges[i]
        )
        if g.kind not in ("line", "quadratic", "cubic"):
            raise ValueError("Expected polynomial edge in the flagged panel")
        ctrl = np.array(a.bpoints())
        xy = units * np.c_[ctrl.real, ctrl.imag]
        # The convex-hull property bounds every parameter value by this maximum.
        numerical.append(np.linalg.norm(np.asarray(g.pts) - xy, axis=1).max())
        warning.append(
            units * max(abs(a.point(t) - b.point(t)) for t in np.linspace(0, 1, 65))
        )
        boundary = np.asarray(material.panel_vertices)[material.edges[i].vertex_range]
        sampled.append(units * nearest(boundary, a))
    return {
        "material_control_bound_mm": max(numerical),
        "warning_material_sample_max_mm": max(warning),
        "mesh_boundary_to_material_mm": max(sampled),
        "preflight_crossings": proper(pre),
        "material_crossings": proper(real),
    }


def run(a):
    folder = a.trial
    reg = read(folder / "protocol.json")
    if reg["rank"] != 41 or digest(folder / "routes.csv") != reg["cut_routes"]:
        raise ValueError("Different flagged cut")
    scale = load_yaml(folder / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "trial": digest(folder / "protocol.json"),
            "code": digest(Path(__file__)),
            "panel": "right_sleeve_f",
            "checks": "all polynomial control points; reconstructed material boundary; proper internal edge crossings",
        },
    )

    @cache
    def load(key):
        return check(folder / "cuts" / key, scale)

    rows = []
    for route in table(folder / "routes.csv"):
        for role in ("cut", "reference"):
            rows.append(
                {
                    **{k: route[k] for k in ("rank", "method", "stage")},
                    "role": role,
                    **load(route[role]),
                }
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("trial", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
