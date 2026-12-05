"""Compare the fabric within 50 mm of the cap on each registered cold-assembly pair."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import igl
import numpy as np
from assemble_routed_seam_memory import BoxMesh
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from restore_marked_sleeve_curves import cap_refs
from score_draped_branch_pair_areas import panel_ids
from summarize_cold_sleeve_routes import summarize
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def band_samples(xy, xyz, faces, cap, *, material=False):
    # Equal-weight, degree-two triangle quadrature, located on the flat material.
    bary = (np.eye(3) * 3 + np.ones((3, 3))) / 6
    samples = (bary @ xy[faces]).reshape(-1, 2)
    delta = np.diff(cap, axis=0)
    norm = np.sum(delta**2, axis=1)
    if np.any(norm == 0):
        raise ValueError("Collapsed native cap segment")
    offsets = samples[:, None, :] - cap[:-1]
    t = np.clip(np.sum(offsets * delta, axis=2) / norm, 0, 1)
    squared = np.sum((offsets - t[:, :, None] * delta) ** 2, axis=2)
    inside = squared.min(axis=1) <= 50**2
    tri = xyz[faces]
    area = (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        / 2
    )
    weights = np.repeat(area / 3, 3)[inside]
    if not len(weights) or not np.isfinite(weights).all() or not weights.sum() > 0:
        raise ValueError("Empty or invalid sleeve band")
    posed = (bary @ tri).reshape(-1, 3)[inside]
    if material:
        face_ids = np.repeat(np.arange(len(faces)), 3)[inside]
        return xy, xyz, faces, samples[inside], posed, face_ids, weights
    return posed, weights


def patches(folder, scale, *, material=False):
    (spec,) = folder.glob("*_specification.json")
    doc = read(spec)
    if (
        hashlib.sha256(
            json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        != folder.name
    ):
        raise ValueError("Changed native cut")
    final = Path(read(folder / "0/drape.json")["final_mesh"])
    if (
        not final.resolve().is_relative_to((folder / "0").resolve())
        or digest(final) != read(folder / "0/registered.json")["mesh"]
    ):
        raise ValueError("Different registered cold drape")
    rest, ff = read_obj(final.with_name(final.name.replace("_sim.obj", "_boxmesh.obj")))
    xyz, faces = read_obj(final)
    mesh = BoxMesh(str(spec), scale)
    mesh.load()
    if not (
        np.array_equal(mesh.faces, faces)
        and np.array_equal(ff, faces)
        and np.allclose(10 * np.asarray(mesh.vertices), rest, rtol=0, atol=1e-6)
    ):
        raise ValueError(
            "Material faces or rest positions differ from the solver input"
        )
    pat = load_garmentcode(doc)
    result = {}
    for name, (_, i) in cap_refs(pat).items():
        p = mesh.panels[name]
        edge = p.edges[-1 - i if pat.panels[name].meta.get("reversed") else i]
        xy = np.asarray(p.panel_vertices) * 10
        tris = np.asarray(p.panel_faces, dtype=np.int64)
        v = np.ascontiguousarray(xyz[panel_ids(mesh, name)])
        samples = band_samples(xy, v, tris, xy[edge.vertex_range], material=material)
        result[name] = samples if material else (v, tris, *samples)
    return result


def directed(source, target, side):
    total = weight = 0.0
    for half in ("f", "b"):
        key = f"{side}_sleeve_{half}"
        _, _, points, weights = source[key]
        vertices, faces, _, _ = target[key]
        sq, _, _ = igl.point_mesh_squared_distance(points, vertices, faces)
        total += np.dot(weights, np.sqrt(np.maximum(sq, 0)))
        weight += weights.sum()
    return total / weight


def run(root, out):
    selection = root / "protocol.json"
    ranks = read(selection)["eligible"]
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "selection": digest(selection),
            "code": digest(Path(__file__)),
            "flat_radius_mm": 50,
            "metric": "symmetric mean posed point-to-corresponding-panel distance, no pose alignment",
        },
    )
    rows = []
    for n in ranks:
        folder = root / f"r{n:03}"
        p = read(folder / "protocol.json")
        if (
            p["rank"] != n
            or p["selection"] != digest(selection)
            or p["settings"] != digest(folder / "release_config.yaml")
            or p["cut_routes"] != digest(folder / "routes.csv")
        ):
            raise ValueError("Different registered cuts or settings")
        scale = load_yaml(folder / "release_config.yaml")["sim"]["config"][
            "resolution_scale"
        ]

        @cache
        def load_cut(cut, folder=folder, scale=scale):
            return patches(folder / "cuts" / cut, scale)

        done = (
            {(r["method"], r["stage"]): r for r in summarize(folder)}
            if (folder / "scores.csv").exists()
            else {}
        )
        for route in table(folder / "routes.csv"):
            row = done.get((route["method"], route["stage"]))
            if row and any(row[k] != v for k, v in route.items()):
                raise ValueError("Route mismatch")
            status = (
                "pending"
                if row is None
                else (
                    "valid"
                    if row["valid_candidate"] == row["valid_reference"] == "1"
                    else "invalid"
                )
            )
            result = {k: route[k] for k in ("rank", "method", "stage", "paper_mm")}
            result.update(
                status=status,
                left_band_mm=None,
                right_band_mm=None,
                left_cap_mm=None,
                right_cap_mm=None,
            )
            if status == "valid":
                candidate, reference = (load_cut(row[k]) for k in ("cut", "reference"))
                for side in ("left", "right"):
                    result[side + "_band_mm"] = (
                        directed(candidate, reference, side)
                        + directed(reference, candidate, side)
                    ) / 2
                    result[side + "_cap_mm"] = row[side + "_cap_mm"]
            rows.append(result)
    if rows:
        atomic_table(out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.selection, a.out)
