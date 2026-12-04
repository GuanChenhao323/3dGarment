"""Cold-assemble the rounded original and rounded recovered right sleeve from the meshing control."""

import argparse
import json
from pathlib import Path

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from repeat_unilateral_rest_meshing import rounded
from score_released_routed_seams import curve_distance
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def run(a):
    proto = read(a.assembly / "protocol.json")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    a.config = a.assembly / "release_config.yaml"
    a.resolution = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    if any(
        proto[k] != digest(v)
        for k, v in (
            ("settings", a.config),
            ("solver", sim),
            ("body", a.body),
            ("texture", a.texture),
            ("routes", a.assembly / "routes.csv"),
        )
    ):
        raise ValueError("Different original cold solver settings")
    (r,) = [
        r
        for r in table(a.assembly / "routes.csv")
        if r["method"] == "source_model"
        and r["step"] == "repair"
        and r["changed"] == "right"
    ]
    rep = [
        s
        for s in table(a.repeats)
        if s["rounded"] == "1" and s["kind"] in ("source", "right")
    ]
    if len(rep) != 4 or len({s["mesh_hash"] for s in rep}) != 1:
        raise ValueError(
            "Rounded source and candidate did not share the tested rest mesh"
        )
    keys = {"source": r["reference"], "right": r["cut"]}
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "archive": digest(a.assembly / "protocol.json"),
            "repeats": digest(a.repeats),
            "script": digest(Path(__file__)),
            "initial_mesh_hash": rep[0]["mesh_hash"],
        },
    )
    paths = {}
    for kind, key in keys.items():
        (src,) = (a.assembly / "cuts" / key).glob("*_specification.json")
        folder = a.out / kind
        folder.mkdir(exist_ok=True)
        dest = folder / src.name
        content = json.dumps(
            rounded(read(src)), sort_keys=True, separators=(",", ":")
        ).encode()
        if not dest.exists():
            dest.write_bytes(content)
        if dest.read_bytes() != content or any(
            s["input_hash"] != digest(dest) for s in rep if s["kind"] == kind
        ):
            raise ValueError("Rounded paper differs from repeated control")
        paths[kind] = dest
    if a.prepare_only:
        return
    collider = native_avatar(a.body)
    rows = []
    caps = {}
    for kind, spec in paths.items():
        tracks, q = curves(spec, 0, a, sim, False)
        row = {
            "kind": kind,
            "completed": int(tracks is not None),
            "valid": 0,
            "cloth_pairs": None,
            "avatar_pairs": None,
            "inside_vertices": None,
            "static": None,
            "solver_self": None,
            "solver_body": None,
            "actual_rest_hash": None,
            "left_cap_vs_rounded_source_mm": None,
            "right_cap_vs_rounded_source_mm": None,
        }
        if tracks is not None:
            mesh = Path(read(spec.parent / "0/drape.json")["final_mesh"])
            row["actual_rest_hash"] = digest(
                mesh.with_name(spec.name.replace("_specification.json", "_boxmesh.obj"))
            )
            v, f = igl.read_triangle_mesh(str(mesh))
            labels = (
                mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
            )
            contact, _ = inspect(v, f, labels, *collider)
            cloth = intersections(v, f)["triangle_pairs"]
            row.update(
                cloth_pairs=cloth,
                avatar_pairs=contact["avatar_pairs"],
                inside_vertices=contact["inside_vertices"],
                static=int(q["static"]),
                solver_self=q["self_collisions"],
                solver_body=q["body_collisions"],
                valid=int(
                    clean(q)
                    and cloth == 0
                    and contact["avatar_pairs"] == contact["inside_vertices"] == 0
                ),
            )
            if row["valid"]:
                caps[kind] = tracks
            if kind in caps and "source" in caps:
                for side in ("left", "right"):
                    names = [side + "_sleeve_" + h for h in ("f", "b")]
                    row[side + "_cap_vs_rounded_source_mm"] = float(
                        np.mean(
                            [
                                curve_distance(tracks[n], caps["source"][n])
                                for n in names
                            ]
                        )
                    )
        rows.append(row)
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assembly", "repeats", "system", "body", "texture", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
