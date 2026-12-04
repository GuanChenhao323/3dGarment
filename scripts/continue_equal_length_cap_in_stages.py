"""Compare stepped cap redrafting with equal-duration continuation of the original and final cuts."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from edit_matched_cap_intents import read
from identify_equal_length_caps_from_surface import BACK, FRONT, cut_area
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_draped_branch_pair_areas import observe
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import BoxMesh
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def registered_link(path, target):
    if not path.exists():
        path.symlink_to(target.resolve())
    if not path.samefile(target):
        raise ValueError("Different registered file")


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    registry = read(a.drapes / "protocol.json")
    restart = a.restarts / "released"
    (baseline,) = restart.glob("*_sim.obj")
    sid = baseline.name[: -len("_sim.obj")]
    specname = sid + "_specification.json"
    box = restart / (sid + "_boxmesh.obj")
    facts = read(restart / "metrics.json")
    if digest(baseline) != facts["restart_mesh"]:
        raise ValueError("Different starting pose")
    specs = {
        m: a.drapes / m / specname for m in ("source", "alternative", "common_receipt")
    }
    if any(digest(p) != registry["cuts"][m] for m, p in specs.items()):
        raise ValueError("Different cut")
    pats = {m: load_garmentcode(read(p)) for m, p in specs.items()}
    for name, panel in pats["source"].panels.items():
        for j, e in enumerate(panel.edges):
            end = pats["alternative"].panels[name].edges[j]
            middle = pats["common_receipt"].panels[name].edges[j]
            if not np.allclose(
                middle.pts, (np.asarray(e.pts) + end.pts) / 2, atol=1e-5, rtol=0
            ):
                raise ValueError("Unverified halfway cut")
    inputs = {}
    for k, d in (
        ("direct", a.restarts / "paired_cuts/alternative"),
        ("source", a.restarts / "release"),
    ):
        q = read(d / "drape.json")
        if q["source_drape_sha256"] != digest(baseline) or not q["continued"]:
            raise ValueError("Different starting pose for prior run")
        inputs[k] = Path(q["final_mesh"])
    cfg = a.drapes / "release_config.yaml"
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    if digest(sim) != registry["simulator"] or digest(cfg) != registry["config"]:
        raise ValueError("Different solver settings")
    record_json(
        a.out / "protocol.json",
        {
            "cold_registry": digest(a.drapes / "protocol.json"),
            "release": digest(baseline),
            "source_pose": digest(inputs["source"]),
            "direct_pose": digest(inputs["direct"]),
            "cuts": {m: digest(p) for m, p in specs.items()},
            "fractions": [0, 0.5, 1],
            "config": digest(cfg),
            "simulator": digest(sim),
        },
    )
    v0, f = igl.read_triangle_mesh(str(baseline))
    v1, g = igl.read_triangle_mesh(str(inputs["direct"]))
    if not np.array_equal(f, g) or v0.shape != v1.shape:
        raise ValueError("Material indices changed")
    curve_file = a.out / "interpolated_contacts.csv"
    if not curve_file.exists():
        rows = []
        for j in range(17):
            t = j / 16
            hits = intersections((1 - t) * v0 + t * v1, f)["triangle_pairs"]
            rows.append({"fraction": t, "triangle_pairs": hits})
        save(curve_file, rows)
    if a.prepare_only:
        return
    areas = [cut_area(pats[m].panels[FRONT]) for m in ("source", "alternative")]
    back = cut_area(pats["source"].panels[BACK])
    resolution = load_yaml(cfg)["sim"]["config"]["resolution_scale"]
    mesh = BoxMesh(str(restart / specname), resolution)
    mesh.load()
    xyz, faces = read_obj(box)
    if not np.array_equal(mesh.faces, faces) or not np.allclose(
        xyz, np.asarray(mesh.vertices) * 10, atol=1e-5, rtol=0
    ):
        raise ValueError("Source mesh differs")
    poses = {**inputs, "release": baseline}
    rows = []
    for name, cut, start in (
        ("half", "common_receipt", "release"),
        ("staged", "alternative", "half"),
        ("direct_twice", "alternative", "direct"),
        ("source_twice", "source", "source"),
    ):
        out = a.out / name
        out.mkdir(exist_ok=True)
        if start not in poses:
            rows.append(
                {"path": name, "completed": 0, "reason": "missing previous state"}
            )
            continue
        initial = out / "input"
        initial.mkdir(exist_ok=True)
        registered_link(initial / specname, restart / specname)
        registered_link(initial / box.name, box)
        initial_mesh = initial / baseline.name
        registered_link(initial_mesh, poses[start])
        record_json(
            out / "inputs.json",
            {
                "chart": digest(restart / specname),
                "box": digest(box),
                "pose": digest(initial_mesh),
                "cut": digest(specs[cut]),
            },
        )
        report = out / "drape.json"
        if not report.exists() and not (out / "failure.json").exists():
            with (out / "solver.log").open("a") as log:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(sim),
                        "--cpu",
                        "--spec",
                        str(specs[cut]),
                        "--out",
                        str(out),
                        "--source-drape",
                        str(initial_mesh),
                        "--continue-drape",
                        "--config",
                        str(cfg),
                        "--texture",
                        str(a.texture),
                    ],
                    check=False,
                    cwd=a.system,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode:
                record_json(
                    out / "failure.json",
                    {"returncode": proc.returncode, "log": digest(out / "solver.log")},
                )
        if not report.exists():
            rows.append({"path": name, "completed": 0, "reason": "solver failed"})
            continue
        q = read(report)
        if (
            not q["continued"]
            or q["source_drape_sha256"] != digest(initial_mesh)
            or q["source_spec_sha256"] != digest(restart / specname)
        ):
            raise ValueError("Unmatched runtime inputs")
        poses[name] = Path(q["final_mesh"])
        result = observe(out, mesh, xyz, faces, *areas, back)
        record_json(out / "metrics.json", result)
        rows.append(dict(path=name, completed=1, **result))
    with TemporaryDirectory(dir=a.out) as td:
        target = Path(td) / "scores.csv"
        save(target, rows)
        target.replace(a.out / "scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drapes", "restarts", "system", "texture", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
