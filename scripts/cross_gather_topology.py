"""Cross fullness allocation and mesh connectivity for one previously registered garment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from native_seam_registration import FixedTopologyBoxMesh, RegisteredBoxMesh
from pilot_registered_gather import digest
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from scipy.spatial.distance import pdist
from trace_draped_seams import read_obj
from trace_registered_gather_motion import fields, registered_meshes

MODES = ("uniform", "central")


def build(spec, resolution, selection, marks):
    idx = selection["native_stitch"]
    short = int(np.argmin(selection["edge_lengths_mm"]))
    cells = {}
    for topology in MODES:
        for allocation in MODES:
            if allocation == topology:
                m = RegisteredBoxMesh(str(spec), resolution, marks[allocation])
            else:
                m = FixedTopologyBoxMesh(
                    str(spec), resolution, marks[allocation], marks[topology]
                )
            m.load()
            s = m.stitches[idx]
            sides = [(s.panel_1, s.edge_1), (s.panel_2, s.edge_2)]
            coords, ids = [], []
            for i, (name, edge) in enumerate(sides):
                panel = m.panels[name]
                local = np.asarray(panel.edges[edge].vertex_range)
                if i == 0 and s.swap:
                    local = local[::-1]
                coords.append(10 * np.asarray(panel.panel_vertices)[local])
                ids.append(np.array([m.verts_loc_glob[name, j] for j in local]))
            if (
                not np.array_equal(*ids)
                or len(set(ids[0])) != sum(selection["intervals"]) + 1
            ):
                raise ValueError("Incomplete or mismatched material pairs")
            cells[topology, allocation] = {
                "points": 10 * np.asarray(m.vertices),
                "faces": np.asarray(m.faces, dtype="<i8"),
                "ids": ids[0],
                "coordinates": coords,
                "short": coords[short],
                "quality": getattr(m, "panel_quality", {}),
            }
    for (t, a), cell in cells.items():
        controls = cells[t, t]
        if not np.array_equal(cell["faces"], controls["faces"]) or not np.array_equal(
            cell["ids"], controls["ids"]
        ):
            raise ValueError(
                "Changing allocation changed the supposedly fixed connectivity"
            )
        if not np.allclose(
            cell["coordinates"], cells[a, a]["coordinates"], rtol=0, atol=1e-6
        ):
            raise ValueError(
                "Changing topology changed the specified CAD material points"
            )
        if not np.allclose(cell["short"], controls["short"], rtol=0, atol=1e-6):
            raise ValueError("Receiving material points differ between allocations")
    return cells


def material_curve(cell, final, sid):
    rest, faces = read_obj(final.parent / (sid + "_boxmesh.obj"))
    xyz, last = read_obj(final)
    if (
        not np.array_equal(faces, cell["faces"])
        or not np.array_equal(faces, last)
        or not np.allclose(rest, cell["points"], rtol=0, atol=1e-6)
        or xyz.shape != rest.shape
    ):
        raise ValueError("Saved simulation does not match the reconstructed mesh")
    return cell["short"], xyz[cell["ids"]]


def contrast(values, weights):
    # Remove the sampling variance of each two-run cell mean in the squared norm.
    total = 0
    noise = 0
    for key, w in weights.items():
        x, y = values[key]
        total = total + w * (x + y) / 2
        noise += w * w * np.mean((x - y) ** 2) / 4
    return {
        "rms_of_cell_mean_contrast_mm": float(np.sqrt(np.mean(total**2))),
        "repeat_corrected_sq_mm": float(np.mean(total**2) - noise),
    }


def run(a):
    sel, original = registered_meshes(a.source)
    batch, body, sid = sel["id"].split("__")
    refdir = a.dataset / batch / body / sid
    spec = refdir / (sid + "_specification.json")
    if [digest(p) for p in (spec, a.config, a.texture)] != [
        sel[k] for k in ("spec_sha256", "config_sha256", "texture_sha256")
    ]:
        raise ValueError("Inputs differ from the original registered experiment")
    files = {k: a.source / (k + ".json") for k in MODES}
    marks = {
        k: {int(i): v for i, v in json.loads(f.read_text()).items()}
        for k, f in files.items()
    }
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    cells = build(spec, resolution, sel, marks)
    meta = {}
    curves, quality = {}, {}
    for (t, k), c in cells.items():
        meta[t + "_" + k] = {
            "vertices": len(c["points"]),
            "faces": len(c["faces"]),
            "face_sha256": hashlib.sha256(c["faces"].tobytes()).hexdigest(),
            "remapped_panels": c["quality"],
        }
        if t == k:
            for i in (1, 2):
                label = f"{k}_{i}"
                d = json.loads((a.source / label / "result.json").read_text())["drape"]
                curves[t, k, i] = material_curve(c, original[label], sid)
                quality[t, k, i] = {
                    x: d[x] for x in ("static", "self_collisions", "body_collisions")
                }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "mesh_audit.json", {"selection": sel, "cells": meta})
    rest_dists = {cell: pdist(c["points"][c["ids"]]) for cell, c in cells.items()}
    allocation_vectors = {
        t: rest_dists[t, "central"] - rest_dists[t, "uniform"] for t in MODES
    }
    native_final = {
        k: np.mean([pdist(curves[k, k, i][1]) for i in (1, 2)], axis=0) for k in MODES
    }
    native_rest = rest_dists["central", "central"] - rest_dists["uniform", "uniform"]
    native_delta = native_final["central"] - native_final["uniform"]
    product = np.linalg.norm(native_rest) * np.linalg.norm(native_delta)
    initial = {
        "allocation_rms_by_topology_mm": {
            t: float(np.sqrt(np.mean(x**2))) for t, x in allocation_vectors.items()
        },
        "topology_rms_by_allocation_mm": {
            k: float(
                np.sqrt(
                    np.mean((rest_dists["central", k] - rest_dists["uniform", k]) ** 2)
                )
            )
            for k in MODES
        },
        "native_final_rms_mm": float(np.sqrt(np.mean(native_delta**2))),
        "native_rest_final_cosine": float(np.dot(native_rest, native_delta) / product)
        if product > 1e-12
        else None,
    }
    record_json(a.out / "initial_state.json", initial)
    if a.prepare_only:
        return
    # Counterbalance simulation order. The diagonal cells already have two independent runs.
    for t, k, i in (
        ("uniform", "central", 1),
        ("central", "uniform", 1),
        ("central", "uniform", 2),
        ("uniform", "central", 2),
    ):
        folder = a.out / f"{t}_{k}_{i}"
        protocol = {
            "id": sel["id"],
            "topology": digest(files[t]),
            "allocation": digest(files[k]),
            "config": sel["config_sha256"],
            "spec": sel["spec_sha256"],
            "texture": sel["texture_sha256"],
            "repeat": i,
        }
        path = folder / "result.json"
        if not path.exists():
            r = compute(
                spec,
                refdir / (sid + "_sim.ply"),
                folder,
                a,
                registration=files[k],
                topology_registration=files[t],
            )
            record_json(path, {**r, "protocol": protocol})
        r = json.loads(path.read_text())
        if r["protocol"] != protocol:
            raise ValueError("Previous simulation differs")
        if r.get("failure"):
            quality[t, k, i] = {"failure": r["failure"]}
            continue
        d = r["drape"]
        mesh = Path(d["final_mesh"]).resolve()
        if (
            not mesh.is_relative_to(folder.resolve())
            or d["registration_sha256"] != protocol["allocation"]
            or d["topology_registration_sha256"] != protocol["topology"]
        ):
            raise ValueError(
                "Expected independent drape with the requested topology and material mapping"
            )
        curves[t, k, i] = material_curve(cells[t, k], mesh, sid)
        quality[t, k, i] = {
            x: d[x] for x in ("static", "self_collisions", "body_collisions")
        }
    comparisons = {}
    for name, i, j in (
        ("native", ("uniform", "uniform"), ("central", "central")),
        ("allocation_on_uniform", ("uniform", "uniform"), ("uniform", "central")),
        ("allocation_on_central", ("central", "uniform"), ("central", "central")),
        ("topology_at_uniform", ("uniform", "uniform"), ("central", "uniform")),
        ("topology_at_central", ("uniform", "central"), ("central", "central")),
    ):
        states = {
            f"{k}_{n}": curves[(*cell, n)]
            for k, cell in zip(MODES, (i, j), strict=True)
            for n in (1, 2)
            if (*cell, n) in curves
        }
        if len(states) == 4:
            comparisons[name] = fields(states)["metrics"]["pair_distances"]
    factorial = {}
    if len(curves) == 8:
        values = {
            cell: [pdist(curves[(*cell, n)][1]) for n in (1, 2)] for cell in cells
        }
        signs = {"uniform": -1, "central": 1}
        factorial["allocation"] = contrast(
            values, {(t, k): signs[k] / 2 for t, k in cells}
        )
        factorial["topology"] = contrast(
            values, {(t, k): signs[t] / 2 for t, k in cells}
        )
        factorial["interaction"] = contrast(
            values, {(t, k): signs[t] * signs[k] for t, k in cells}
        )
    record_json(
        a.out / "summary.json",
        {
            "id": sel["id"],
            "quality": {f"{t}_{k}_{i}": q for (t, k, i), q in quality.items()},
            "paired": comparisons,
            "factorial": factorial,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "out", "config", "texture", "system-dir", "dataset"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, v.resolve())
    run(args)
