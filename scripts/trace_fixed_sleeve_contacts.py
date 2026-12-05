"""Read every CPU frame of a verified cold replay and follow the same terminal face pairs."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import igl
import numpy as np
from edit_matched_cap_intents import read
from igl.copyleft.cgal import remesh_self_intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from pygarment.meshgen import simulation
from register_paired_sleeve_bodies import load_yaml
from simulate_garmentcode_control import main as solve
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table


def contacts(vertices, faces):
    _, _, pairs, _, _ = remesh_self_intersections(
        np.asarray(vertices, dtype=float), faces, detect_only=True
    )
    return {tuple(sorted((int(i), int(j)))) for i, j in pairs}


def run(a):
    fixed = read(a.fixed / "protocol.json")
    cfg = a.assembly / "release_config.yaml"
    controls = a.assembly / "rounding_controls/protocol.json"
    solver = Path(__file__).with_name("simulate_garmentcode_control.py")
    if (
        fixed["controls"] != digest(controls)
        or fixed["solver"] != digest(solver)
        or fixed["settings"] != digest(cfg)
        or not fixed["cold"]
    ):
        raise ValueError("Changed cold solver or intervention")
    runs = {r["method"]: r for r in read(controls)["runs"]}
    scores = {r["method"]: r for r in table(a.fixed / "scores.csv")}
    if set(scores) != set(runs) or any(r["completed"] != "1" for r in scores.values()):
        raise ValueError("Incomplete factorial endpoints")
    endpoints, observations = {}, {}
    faces = None
    for name in runs:
        report = read(a.fixed / name / "drape.json")
        mesh = Path(report["final_mesh"])
        if (
            not mesh.resolve().is_relative_to((a.fixed / name).resolve())
            or report["continued"]
            or report["source_drape_sha256"] != fixed["anchor"]
        ):
            raise ValueError("Unexpected archived start or final mesh")
        verts, tri = igl.read_triangle_mesh(str(mesh))
        if faces is not None and not np.array_equal(faces, tri):
            raise ValueError("Unequal material indices between interventions")
        faces = tri
        pairs = contacts(verts, faces)
        if len(pairs) != int(scores[name]["cloth_pairs"]):
            raise ValueError("Different archived contact count")
        endpoints[name] = pairs
        observations[name] = (mesh, report)
    tracked = sorted(set.union(*endpoints.values()))
    old, expected = observations[a.method]
    anchor = Path(expected["source_drape_path"])
    if digest(anchor) != fixed["anchor"]:
        raise ValueError("Changed source drape")
    (spec,) = (a.assembly / "cuts" / runs[a.method]["cut"]).glob("*_specification.json")
    target = a.out / a.method
    target.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "fixed": digest(a.fixed / "protocol.json"),
            "code": digest(Path(__file__)),
            "finals": {k: digest(v[0]) for k, v in observations.items()},
            "tracked": [list(pair) for pair in tracked],
            "sample": "CPU initialization and end of every frame; unchanged native stepping",
            "settings": digest(cfg),
            "texture": digest(a.texture),
        },
    )
    # Bind the readout outside the frozen solver. The original method still steps and tests convergence.
    native_sequence = simulation.sim_frame_sequence
    rows = []

    def observe(g):
        if not np.array_equal(g.f_cloth, faces):
            raise ValueError("Live face ordering differs from archived mesh")
        pairs = contacts(g.current_verts, faces)
        mask = sum(1 << i for i, pair in enumerate(tracked) if pair in pairs)
        rows.append(
            {
                "rank": runs[a.method]["rank"],
                "method": a.method,
                "frame": int(g.frame),
                "cloth_pairs": len(pairs),
                "tracked_count": mask.bit_count(),
                "tracked_mask": mask,
            }
        )

    def record_sequence(g, *args, **kwargs):
        observe(g)
        step = g.run_frame

        def recorded_step():
            step()
            observe(g)

        with patch.object(g, "run_frame", recorded_step):
            return native_sequence(g, *args, **kwargs)

    with TemporaryDirectory(dir=target) as scratch:
        out = Path(scratch).resolve()
        args = [
            str(solver),
            "--cpu",
            "--spec",
            str(spec.resolve()),
            "--out",
            str(out),
            "--config",
            str(cfg.resolve()),
            "--texture",
            str(a.texture.resolve()),
            "--source-drape",
            str(anchor.resolve()),
        ]
        original = Path.cwd()
        try:
            os.chdir(a.system)
            with (
                patch.object(sys, "argv", args),
                patch.object(simulation, "sim_frame_sequence", record_sequence),
            ):
                solve()
        finally:
            os.chdir(original)
        report = read(out / "drape.json")
        keys = (
            "frame",
            "particles",
            "static",
            "self_collisions",
            "body_collisions",
            "continued",
            "source_drape_sha256",
        )
        if any(report[k] != expected[k] for k in keys):
            raise ValueError("Replay changed final state")
        replay = Path(report["final_mesh"])
        if not replay.resolve().is_relative_to(out) or digest(replay) != digest(old):
            raise ValueError("Replay changed final OBJ")
    if [v["frame"] for v in rows] != list(range(-1, expected["frame"] + 1)):
        raise ValueError("Missing or repeated frame")
    mask = sum(1 << i for i, pair in enumerate(tracked) if pair in endpoints[a.method])
    if rows[-1]["tracked_mask"] != mask or rows[-1]["cloth_pairs"] != len(
        endpoints[a.method]
    ):
        raise ValueError("Final live contact set differs from saved mesh")
    atomic_table(target / "frames.csv", rows)
    present = [r["frame"] for r in rows if r["tracked_count"]]
    boundaries = [r["frame"] for r in rows if r["tracked_mask"] != mask]
    settings = load_yaml(cfg)["sim"]["config"]
    summary = {
        "rank": runs[a.method]["rank"],
        "method": a.method,
        "frame": expected["frame"],
        "initial_pairs": rows[0]["cloth_pairs"],
        "initial_tracked": rows[0]["tracked_count"],
        "final_pairs": rows[-1]["cloth_pairs"],
        "first_tracked": min(present, default=None),
        "frames_with_tracked": len(present),
        "terminal_mask_stable_from": max(boundaries, default=-2) + 1,
        "gravity_frame": settings["zero_gravity_steps"],
        "full_mesh_peak_pairs": max(r["cloth_pairs"] for r in rows),
    }
    atomic_table(target / "summary.csv", [summary])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assembly", "fixed", "system", "texture", "out"):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument(
        "method", choices=("target", "left_rounded", "right_rounded", "both_rounded")
    )
    run(p.parse_args())
