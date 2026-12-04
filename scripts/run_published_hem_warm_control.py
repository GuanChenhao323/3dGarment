"""Compare a source, a published length edit and two matched repairs from one released garment pose."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from drape_published_length_feedback import hems
from drape_transverse_sleeve_repair import read_seams, read_tracks
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save

METHODS = ("source", "published_target", "received_five", "archived_five")


def run(a):
    p = read(a.cold / "protocol.json")
    check = read(a.prepared / "registration.json")
    if (
        not check["verified"]
        or digest(a.cold / "protocol.json") != check["cold"]
        or digest(a.config) != check["config"]
        or digest(a.roster / "registration.json") != p["registry"]
    ):
        raise ValueError("Different cold, source or material geometry")
    c = read(a.roster / "registration.json")["cases"][p["rank"] - 1]
    folder = a.data.joinpath(*c["gid"].split("__"))
    sid = folder.name
    d = a.prepared / "source"
    sp = d / (sid + "_specification.json")
    mesh = d / (sid + "_sim.obj")
    if (
        digest(folder / (sid + "_specification.json")) != c["spec"]
        or digest(folder / (sid + "_sim.ply")) != check["release_pose"]
    ):
        raise ValueError("Changed published source")
    ref = read(sp)
    benchmark = read(folder / sp.name)
    benchmark["pattern"]["panel_order"] = [
        k for k in benchmark["pattern"]["panel_order"] if k is not None
    ]
    if ref != benchmark:
        raise ValueError("Initialization cut differs from source")
    with (a.prepared / "cuts.csv").open() as f:
        cut_rows = {r["method"]: r for r in csv.DictReader(f)}
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    res = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": digest(a.prepared / "registration.json"),
            "cuts": digest(a.prepared / "cuts.csv"),
            "cold": check["cold"],
            "pose": digest(mesh),
            "rest": digest(d / (sid + "_boxmesh.obj")),
            "source": digest(sp),
            "simulator": digest(sim),
            "methods": list(METHODS),
        },
    )
    if a.prepare_only:
        return
    results = {}
    curves = {}
    for m in METHODS:
        cut = a.prepared / m / sp.name
        if m != "source" and (
            cut_rows[m]["available"] != "1" or cut_rows[m]["cut"] != digest(cut)
        ):
            raise ValueError("Material continuation not verified")
        out = a.out / m
        out.mkdir(exist_ok=True)
        report = out / "drape.json"
        if not report.exists() and not (out / "failure.json").exists():
            with (out / "solver.log").open("a") as log:
                rc = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(sim),
                        "--cpu",
                        "--spec",
                        str(cut),
                        "--out",
                        str(out),
                        "--source-drape",
                        str(mesh),
                        "--continue-drape",
                        "--config",
                        str(a.config),
                        "--texture",
                        str(a.texture),
                    ],
                    cwd=a.system,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                ).returncode
            if rc:
                record_json(
                    out / "failure.json",
                    {"returncode": rc, "log": digest(out / "solver.log")},
                )
        if not report.exists():
            results[m] = {"method": m, "completed": 0, "clean": 0}
            continue
        q = read(report)
        final = Path(q["final_mesh"])
        if (
            q["backend"] != "cpu"
            or not q["continued"]
            or not q["independent_previous_frame"]
            or q["source_drape_sha256"] != digest(mesh)
            or q["source_spec_sha256"] != digest(sp)
            or not final.resolve().is_relative_to(out.resolve())
        ):
            raise ValueError("Wrong simulation or source pose")
        v, f = igl.read_triangle_mesh(str(final))
        if not np.array_equal(f, igl.read_triangle_mesh(str(mesh))[1]):
            raise ValueError("Material indices changed")
        labels = (
            final.with_name(final.stem + "_segmentation.txt").read_text().splitlines()
        )
        contact = intersections(v, f, labels)
        record_json(out / "surface.json", dict(mesh=digest(final), **contact))
        with TemporaryDirectory(dir=a.out) as td:
            w = Path(td)
            probe = w / final.name
            probe.symlink_to(final)
            (w / (sid + "_boxmesh.obj")).symlink_to(d / (sid + "_boxmesh.obj"))
            cp = read_seams(ref, probe, res, w)
            hm = read_tracks(ref, probe, res, w, hems(ref, arm))
            if len(cp) != 4 or len(hm) != 4:
                raise ValueError("Lost registered sleeve material curves")
        curves[m] = cp, hm
        clean = q["static"] and not (
            contact["triangle_pairs"] or q["self_collisions"] or q["body_collisions"]
        )
        results[m] = {
            "method": m,
            "completed": 1,
            "frame": q["frame"],
            "static": int(q["static"]),
            "self_count": q["self_collisions"],
            "body": q["body_collisions"],
            "triangle_pairs": contact["triangle_pairs"],
            "clean": int(clean),
        }
    for m in METHODS:
        r = results[m]
        r["valid_pair"] = int(bool(r["clean"] and results["published_target"]["clean"]))
        if m in curves and "published_target" in curves:
            for label, values, target in zip(
                ("cap", "hem"), curves[m], curves["published_target"], strict=True
            ):
                r[label + "_mm"] = float(
                    np.mean([curve_distance(values[k], target[k]) for k in target])
                )
    save(a.out / "scores.csv", list(results.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "roster",
        "cold",
        "prepared",
        "config",
        "system",
        "texture",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
