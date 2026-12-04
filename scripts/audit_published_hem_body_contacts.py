"""Locate cloth/avatar triangle intersections on the exact released and simulated material poses."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
import trimesh
import yaml
from edit_matched_cap_intents import read
from igl.copyleft.cgal import intersect_other
from localize_sleeve_damage import digest
from run_published_hem_warm_control import METHODS
from test_shared_sleeve_reach_families import save


def inspect(v, f, labels, body, body_faces, oriented):
    pairs = intersect_other(v, f, body, body_faces, detect_only=True)[0]
    cloth_ids = np.unique(pairs[:, 0]) if len(pairs) else []
    if len(labels) != len(v):
        raise ValueError("Different segmentation indexing")
    groups = Counter()
    for i in cloth_ids:
        names = {labels[k] for k in f[i] if not labels[k].startswith("stitch_")}
        groups[next(iter(names)) if len(names) == 1 else "seam_or_mixed"] += 1
    row = {
        "avatar_pairs": len(pairs),
        "cloth_faces": len(cloth_ids),
        "cloth_faces_by_panel": json.dumps(groups, sort_keys=True),
        "oriented_closed": int(oriented),
    }
    inside = None
    if oriented:
        signed = (
            igl.signed_distance(
                v, body, body_faces, sign_type=igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
            )[0]
            * 10
        )
        if not np.all(np.isfinite(signed)):
            raise ValueError("Invalid signed distance")
        inside = set(np.flatnonzero(signed < -1e-5))
        row.update(
            inside_vertices=len(inside),
            deepest_mm=max(0, -signed.min()),
            inside_by_label=json.dumps(
                Counter(labels[i] for i in inside), sort_keys=True
            ),
        )
    return row, inside


def native_avatar(path):
    vb, fb = igl.read_triangle_mesh(str(path))
    vb *= 100
    vb[:, 1] -= min(0, vb[:, 1].min())
    solid = trimesh.Trimesh(vb, fb, process=False)
    oriented = solid.is_watertight and solid.is_winding_consistent
    if oriented and solid.volume < 0:
        fb = fb[:, ::-1].copy()
    return vb, fb, oriented


def run(a):
    cold = read(a.cold / "protocol.json")
    prep = read(a.prepared / "registration.json")
    config = a.config

    cfg = yaml.safe_load(config.read_text())["sim"]["config"]
    if (
        cfg["options"]["enable_body_smoothing"]
        or digest(a.body) != cold["body"]
        or digest(config) != cold["config"]
        or prep["cold"] != digest(a.cold / "protocol.json")
    ):
        raise ValueError("Body or pose does not match the static native collider")
    vb, fb, oriented = native_avatar(a.body)
    (original,) = (a.prepared / "source").glob("*_sim.obj")
    registration = read(a.warm / "protocol.json")
    if digest(original) != registration["pose"]:
        raise ValueError("Changed published pose")
    refv, reff = igl.read_triangle_mesh(str(original))
    warm_mesh = Path(read(a.warm / "source/drape.json")["final_mesh"])

    def labels(p):
        return p.with_name(p.stem + "_segmentation.txt").read_text().splitlines()

    metrics, reference = inspect(refv, reff, labels(warm_mesh), vb, fb, oriented)
    corrected = "pose_correction" in prep
    rows = [
        dict(
            mode="corrected_start" if corrected else "published",
            method="source",
            mesh=digest(original),
            **metrics,
        )
    ]
    for mode, root, names in (
        ("cold", a.cold, cold["cuts"]),
        ("warm", a.warm, METHODS),
    ):
        for m in names:
            target = root / m
            if mode == "cold":
                target = target / "0"
            if not (target / "drape.json").exists():
                if a.partial:
                    continue
                if (target / "failure.json").exists():
                    rows.append({"mode": mode, "method": m, "completed": 0})
                    continue
                raise ValueError("Simulation has not finished")
            report = read(target / "drape.json")
            p = Path(report["final_mesh"])
            if not p.resolve().is_relative_to(target.resolve()):
                raise ValueError("Different simulation output")
            v, f = igl.read_triangle_mesh(str(p))
            if mode == "warm" and (
                not np.array_equal(f, reff)
                or report["source_drape_sha256"] != registration["pose"]
            ):
                raise ValueError("Warm material identities changed")
            stats, inside = inspect(v, f, labels(p), vb, fb, oriented)
            if mode == "warm" and reference is not None:
                field = "inside_in_start" if corrected else "inside_already_published"
                stats[field] = len(inside & reference)
                stats["inside_new"] = len(inside - reference)
            rows.append(
                dict(
                    mode=mode,
                    method=m,
                    completed=1,
                    mesh=digest(p),
                    solver_count=report["body_collisions"],
                    **stats,
                )
            )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "body.csv"
        save(p, rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cold", "prepared", "warm", "config", "body", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--partial", action="store_true")
    run(p.parse_args())
