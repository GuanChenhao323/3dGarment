"""Trace each assembled sleeve edge at rest or measure the junction position of a split cap."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from assemble_external_arc_edit import cap_roles
from assemble_routed_seam_memory import BoxMesh
from calibrate_full_sleeve_edges import ordered_curves
from edit_matched_cap_intents import read
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import registered_curves
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from test_subdivision_sleeve_edits import NAMES, chains, cubic_values
from test_versioned_native_programs import render

from sewable.core.pattern import load_garmentcode


def rest(root):
    resolution = load_yaml(root / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    rows = []
    for route in table(root / "routes.csv"):
        (path,) = (root / "cuts" / route["cut"]).glob("*_specification.json")
        roles = {
            edge: edge for parts in cap_roles(read(path)).values() for edge in parts
        }
        knots = ordered_curves(path, resolution, roles)
        mesh = BoxMesh(str(path), resolution)
        mesh.load()
        xyz = np.asarray(mesh.vertices) * 10
        faces = np.asarray(mesh.faces)
        edges = {
            tuple(sorted(pair))
            for columns in ((0, 1), (1, 2), (2, 0))
            for pair in faces[:, columns]
        }
        tracks, miss = registered_curves(xyz, xyz, edges, knots)
        if miss or set(tracks) != set(roles):
            raise ValueError(f"Missing material correspondence: {miss}")
        rows.append(
            {
                "method": route["method"],
                "segments": len(tracks),
                "vertices": len(xyz),
                "faces": len(faces),
                "trace_knots": sum(map(len, tracks.values())),
                "max_remap_mm": max(
                    float(np.linalg.norm(tracks[k] - knots[k], axis=1).max())
                    for k in tracks
                ),
            }
        )
    atomic_table(root / "rest_tracks.csv", rows)


def junctions(a):
    rows = []
    ranks = sorted(
        {
            int(r["rank"])
            for r in table(a.bounds / "scores.csv")
            if r["stage"] == "edit" and r["same_topology"] == "0"
        }
    )
    for rank in ranks:
        gid = read(a.cohort / "protocol.json")["roster"][rank - 1]["gid"]
        sample = a.data.joinpath(*gid.split("__"))
        current = render(gid, sample)
        with TemporaryDirectory(dir=a.out) as tmp:
            dest = Path(tmp) / "older.json"
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("test_versioned_native_programs.py"),
                    "render",
                    gid,
                    sample,
                    dest,
                ],
                check=True,
                env={
                    **os.environ,
                    "PYTHONPATH": str(a.overlay)
                    + os.pathsep
                    + os.environ["PYTHONPATH"],
                },
            )
            older = read(dest)
        editions = (current, older)
        patterns = [load_garmentcode(v["exact_repair"]) for v in editions]
        for panel in sorted(NAMES):
            shapes = [chains(p, panel) for p in patterns]
            if len(shapes[0][1]) == len(shapes[1][1]):
                continue
            for edition, shape in zip(editions, shapes, strict=True):
                points = [
                    cubic_values(
                        np.asarray(shape[0].edges[i].pts), np.linspace(0, 1, 257)
                    )
                    for i in shape[1]
                ]
                lengths = [
                    np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in points
                ]
                rows.append(
                    {
                        "rank": rank,
                        "source": edition["scipy"],
                        "panel": panel,
                        "segments": len(lengths),
                        "first_fraction": lengths[0] / sum(lengths),
                    }
                )
    atomic_table(a.out / "split_fractions.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="audit", required=True)
    sub.add_parser("rest").add_argument("assembly", type=Path)
    j = sub.add_parser("junctions")
    for key in ("cohort", "bounds", "data", "overlay", "out"):
        j.add_argument(key, type=Path)
    args = p.parse_args()
    if args.audit == "rest":
        rest(args.assembly)
    else:
        junctions(args)
