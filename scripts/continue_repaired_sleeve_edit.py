"""Compare the oracle and quantized edit on the material mesh of the actual accepted repair."""

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from calibrate_full_sleeve_edges import ordered_curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from native_drape_continuation import initialize
from prepare_recovered_drapes import record_json
from pygarment.meshgen import simulation
from register_paired_sleeve_bodies import load_yaml
from restore_marked_sleeve_curves import cap_refs
from score_released_routed_seams import curve_distance, registered_curves
from simulate_garmentcode_control import main as solve
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def run(a):
    study = read(a.assembly / "protocol.json")
    cfg = a.assembly / "release_config.yaml"
    ref = read(a.reference / "protocol.json")
    solver = Path(__file__).with_name("simulate_garmentcode_control.py")
    if (
        study["settings"] != digest(cfg)
        or study["reference"] != digest(a.reference / "protocol.json")
        or ref["solver"] != digest(solver)
        or ref["texture"] != digest(a.texture)
        or ref["body"] != digest(a.body)
        or digest(
            a.system
            / read(a.system / "system.json")["bodies_default_path"]
            / "mean_all.obj"
        )
        != ref["body"]
        or study["cut_routes"] != digest(a.assembly / "routes.csv")
    ):
        raise ValueError("Different cuts, simulation, collider or material")
    route = {
        r["stage"]: r
        for r in table(a.assembly / "routes.csv")
        if r["method"] == "declared_parameters_7"
    }
    cut = a.assembly / "cuts" / route["repair"]["cut"]
    check = next(
        r for r in table(a.assembly / "assemblies.csv") if r["cut"] == cut.name
    )
    if check["valid"] != "1" or route["repair"]["paper_pass"] != "1":
        raise ValueError(
            "The actual pre-edit repair did not pass the CAD and drape checks"
        )
    anchor = Path(read(cut / "0/drape.json")["final_mesh"])
    if digest(anchor) != read(cut / "0/registered.json")[
        "mesh"
    ] or not anchor.resolve().is_relative_to((cut / "0").resolve()):
        raise ValueError("Different pre-edit source")
    (spec,) = cut.glob("*_specification.json")
    archived = anchor.with_name(spec.name)
    if read(archived) != read(spec):
        raise ValueError("Archived repair differs from accepted pattern")
    rest = anchor.with_name(anchor.name.replace("_sim.obj", "_boxmesh.obj"))
    a.out.mkdir(parents=True, exist_ok=True)
    modes = ("cold", "pose_only", "continuation")
    edits = {"target": route["edit"]["reference"], "candidate": route["edit"]["cut"]}
    record_json(
        a.out / "protocol.json",
        {
            "assembly": digest(a.assembly / "protocol.json"),
            "anchor": digest(anchor),
            "rest": digest(rest),
            "edits": edits,
            "settings": digest(cfg),
            "solver": digest(solver),
            "code": digest(Path(__file__)),
            "modes": list(modes),
        },
    )
    if a.mode == "score":
        rest_mm, faces = read_obj(rest)
        edges = {
            tuple(sorted((i, j)))
            for x, y, z in faces
            for i, j in ((x, y), (y, z), (z, x))
        }
        pat = load_garmentcode(read(spec))
        roles = {
            name: (
                name,
                len(pat.panels[name].edges) - 1 - i
                if pat.panels[name].meta.get("reversed")
                else i,
            )
            for name, (_, i) in cap_refs(pat).items()
        }
        knots = ordered_curves(
            archived, load_yaml(cfg)["sim"]["config"]["resolution_scale"], roles
        )
        avatar = native_avatar(a.body)
        rows = []
        for mode in modes:
            curves = {}
            for role in edits:
                folder = a.out / mode / role
                if not (folder / "drape.json").exists():
                    continue
                d = read(folder / "drape.json")
                mesh = Path(d["final_mesh"])
                if (
                    not mesh.resolve().is_relative_to(folder.resolve())
                    or not d["independent_previous_frame"]
                    or d["source_drape_sha256"] != digest(anchor)
                    or d["continued"] != (mode == "continuation")
                    or d["backend"] != "cpu"
                ):
                    raise ValueError("Unexpected solver start")
                xyz, ff = read_obj(mesh)
                if not np.array_equal(ff, faces) or len(xyz) != len(rest_mm):
                    raise ValueError("Material identities changed")
                v, f = igl.read_triangle_mesh(str(mesh))
                labels = (
                    mesh.with_name(mesh.stem + "_segmentation.txt")
                    .read_text()
                    .splitlines()
                )
                body, _ = inspect(v, f, labels, *avatar)
                cloth = intersections(v, f)["triangle_pairs"]
                valid = bool(
                    clean(d)
                    and cloth == body["avatar_pairs"] == body["inside_vertices"] == 0
                )
                row = {
                    "rank": study["rank"],
                    "method": mode,
                    "role": role,
                    "frame": d["frame"],
                    "static": int(d["static"]),
                    "solver_self": d["self_collisions"],
                    "solver_body": d["body_collisions"],
                    "cloth_pairs": cloth,
                    "avatar_pairs": body["avatar_pairs"],
                    "inside_vertices": body["inside_vertices"],
                    "valid": int(valid),
                    "left_cap_mm": None,
                    "right_cap_mm": None,
                }
                if valid:
                    curves[role], miss = registered_curves(rest_mm, xyz, edges, knots)
                    if miss or len(curves[role]) != 4:
                        raise ValueError("Missing material sleeve track")
                    if role == "candidate" and "target" in curves:
                        for side in ("left", "right"):
                            row[side + "_cap_mm"] = float(
                                np.mean(
                                    [
                                        curve_distance(
                                            curves[role][key], curves["target"][key]
                                        )
                                        for key in (
                                            side + "_sleeve_f",
                                            side + "_sleeve_b",
                                        )
                                    ]
                                )
                            )
                rows.append(row)
        if rows:
            atomic_table(a.out / "scores.csv", rows)
        return
    out = a.out / a.mode / a.role
    out.mkdir(parents=True, exist_ok=True)
    if (out / "drape.json").exists():
        return
    edit = a.assembly / "cuts" / edits[a.role] / spec.name
    args = [
        str(solver),
        "--cpu",
        "--spec",
        str(edit),
        "--out",
        str(out),
        "--config",
        str(cfg),
        "--texture",
        str(a.texture),
        "--source-drape",
        str(anchor),
    ]
    if a.mode == "continuation":
        args.append("--continue-drape")
    native = simulation.sim_frame_sequence

    def sequence(g, *args, **kwargs):
        if a.mode == "pose_only":
            pose, _ = read_obj(anchor)
            initialize(g, pose / 10)
        return native(g, *args, **kwargs)

    os.chdir(a.system)
    with (
        patch.object(sys, "argv", args),
        patch.object(simulation, "sim_frame_sequence", sequence),
    ):
        solve()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assembly", "reference", "system", "body", "texture", "out"):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument("mode", choices=("cold", "pose_only", "continuation", "score"))
    p.add_argument("role", choices=("target", "candidate"), nargs="?", default="target")
    run(p.parse_args())
