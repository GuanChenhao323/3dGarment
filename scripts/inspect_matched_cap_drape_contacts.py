"""Independently count intersecting cloth triangles in the released and reconstructed garments."""

import argparse
from collections import Counter
from pathlib import Path

import igl
import numpy as np
from edit_matched_cap_intents import read
from igl.copyleft.cgal import remesh_self_intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def intersections(v, f, labels=None):
    if np.any((f[:, 0] == f[:, 1]) | (f[:, 0] == f[:, 2]) | (f[:, 1] == f[:, 2])):
        raise ValueError("Welding produced a collapsed face")
    _, _, pairs, _, _ = remesh_self_intersections(v, f, detect_only=True)
    groups = Counter()
    if labels is not None:
        if len(labels) != len(v):
            raise ValueError("Unverified segmentation indexing")

        def panel(i):
            s = {labels[k] for k in f[i] if not labels[k].startswith("stitch_")}
            return next(iter(s)) if len(s) == 1 else "unassigned"

        for i, j in pairs:
            groups["/".join(sorted((panel(i), panel(j))))] += 1
    return {
        "vertices": len(v),
        "faces": len(f),
        "triangle_pairs": len(pairs),
        "by_panel": dict(groups),
    }


def release_surface(folder, sim):
    rest = folder / (folder.name + "_boxmesh.ply")
    rv, rf = igl.read_triangle_mesh(str(rest))
    v, f = igl.read_triangle_mesh(str(sim))
    if rv.shape != v.shape or not np.array_equal(rf, f):
        raise ValueError("Released indexing changed between rest and drape")
    # The PLY repeats vertices at UV boundaries. Merge only exact coincidences
    # in both the rest mesh and final mesh; no spatial-radius weld is applied.
    _, idx, inv = np.unique(
        np.c_[rv, v], axis=0, return_index=True, return_inverse=True
    )
    release = intersections(v[idx], inv.ravel()[f])
    return {
        "release": release,
        "release_rest": digest(rest),
        "release_surface": digest(sim),
        "release_raw_vertices": len(v),
        "code": digest(Path(__file__)),
    }


def run(a):
    protocol = read(a.drapes / "protocol.json")
    if digest(a.roster / "registration.json") != protocol["registry"]:
        raise ValueError("Different garment")
    roster = read(a.roster / "registration.json")["cases"]
    if a.screen_references:
        rows = []
        for rank in sorted(protocol["eligible"]):
            c = roster[rank - 1]
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            metrics = release_surface(folder, folder / (folder.name + "_sim.ply"))
            rows.append(dict(rank=rank, **metrics))
        record_json(
            a.out,
            {"original_protocol": digest(a.drapes / "protocol.json"), "rows": rows},
        )
        return
    c = roster[protocol["rank"] - 1]
    folder = a.dataset.joinpath(*c["gid"].split("__"))
    sim = folder / (folder.name + "_sim.ply")
    if digest(sim) != protocol["reference_surface"]:
        raise ValueError("Different released reference")
    result = release_surface(folder, sim)
    for name in a.methods:
        folder = a.drapes / name / str(a.start)
        report = read(folder / "drape.json")
        p = Path(report["final_mesh"])
        verts, faces = igl.read_triangle_mesh(str(p))
        labels = p.with_name(p.stem + "_segmentation.txt").read_text().splitlines()
        result[name] = dict(
            mesh=digest(p),
            static=report["static"],
            native_self=report["self_collisions"],
            native_body=report["body_collisions"],
            **intersections(verts, faces, labels),
        )
    record_json(a.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "roster", "drapes", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=(
            "source",
            "alternative",
            "common_receipt",
            "restored_source",
            "restored_alternative",
        ),
        default=["source"],
    )
    p.add_argument("--screen-references", action="store_true")
    p.add_argument("--start", choices=(0, 1), type=int, default=0)
    run(p.parse_args())
