"""Evaluate warm drapes against the same registered material particles on the front cap."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from scipy.spatial import cKDTree
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save


def run(drapes, restarts, out, controls):
    proto = read(drapes / "protocol.json")
    config = drapes / "release_config.yaml"
    if digest(config) != proto["config"]:
        raise ValueError("Changed simulation settings")
    resolution = load_yaml(config)["sim"]["config"]["resolution_scale"]
    (spec,) = (drapes / "source").glob("*_specification.json")
    if digest(spec) != proto["cuts"]["source"]:
        raise ValueError("Changed source")
    box_report = read(drapes / "source/0/drape.json")
    cold = Path(box_report["final_mesh"])
    points, faces = igl.read_triangle_mesh(str(cold))
    facts = read(restarts / "released/metrics.json")
    if digest(cold) != facts["native_pose"]:
        raise ValueError("Changed cold start")
    with TemporaryDirectory(dir=restarts) as temp:
        caps = read_seams(read(spec), cold, resolution, Path(temp))
    index = {}
    for k in ("right_sleeve_f", "left_sleeve_f"):
        d, i = cKDTree(points * 10).query(caps[k], k=2)
        if d[:, 0].max() > 0.001 or d[:, 1].min() <= 0.001:
            raise ValueError("Ambiguous cap particle index")
        index[k] = i[:, 0]
    (rmesh,) = (restarts / "released").glob("*_sim.obj")
    release, rf = igl.read_triangle_mesh(str(rmesh))
    if digest(rmesh) != facts["restart_mesh"] or not np.array_equal(faces, rf):
        raise ValueError("Changed published start")
    poses = {"published": release, "cold": points}
    quality = {}
    dirs = {
        "release_restart": restarts / "release",
        "native_restart": restarts / "native",
    }
    if not controls:
        dirs.update(
            {k: restarts / "paired_cuts" / k for k in proto["cuts"] if k != "source"}
        )
    for name, directory in dirs.items():
        q = read(directory / "drape.json")
        pose = Path(q["final_mesh"])
        expected = (
            facts["native_pose"] if name == "native_restart" else facts["restart_mesh"]
        )
        if (
            not pose.resolve().is_relative_to(directory.resolve())
            or q["source_drape_sha256"] != expected
            or not q["continued"]
        ):
            raise ValueError("Changed restart lineage")
        original = "source" if name in ("release_restart", "native_restart") else name
        (target_spec,) = (drapes / original).glob("*_specification.json")
        if digest(target_spec) != proto["cuts"][original]:
            raise ValueError("Target cut changed")
        if read(pose.with_name(spec.name))["pattern"] != read(target_spec)["pattern"]:
            raise ValueError("Simulated cut differs from its registered input")
        v, f = igl.read_triangle_mesh(str(pose))
        if v.shape != points.shape or not np.array_equal(faces, f):
            raise ValueError("Changed material triangulation")
        labels = (
            pose.with_name(pose.stem + "_segmentation.txt").read_text().splitlines()
        )
        cont = intersections(v, f, labels)
        quality[name] = {
            "static": int(q["static"]),
            "self_count": q["self_collisions"],
            "body": q["body_collisions"],
            "triangle_pairs": cont["triangle_pairs"],
            "sleeve_pairs": sum(
                n for k, n in cont["by_panel"].items() if "sleeve" in k
            ),
        }
        poses[name] = v
    rows = []
    for name, v in poses.items():
        pulse = {"method": name, **quality.get(name, {})}
        for reference in (
            ("published", "cold")
            if controls
            else ("published", "release_restart", "alternative")
        ):
            ref = poses[reference]
            ds = [curve_distance(v[ids] * 10, ref[ids] * 10) for ids in index.values()]
            pulse[reference + "_cap_mm"] = np.mean(ds)
            delta = np.linalg.norm(v - ref, axis=1) * 10
            pulse[reference + "_median_particle_mm"] = np.median(delta)
            pulse[reference + "_p95_particle_mm"] = np.quantile(delta, 0.95)
        rows.append(pulse)
    save(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drapes", "restarts", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    run(a.drapes, a.restarts, a.out, a.controls)
