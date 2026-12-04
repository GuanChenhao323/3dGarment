"""Cold-start three arrangements of the same edited garment using its published physics settings."""

import argparse
import json
from pathlib import Path

import igl
import numpy as np
import yaml
from audit_published_hem_body_contacts import inspect, native_avatar
from diagnose_native_gather_drape import simulation_settings
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import registered_spec
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from summarize_sleeve_material_repair import read as table
from test_native_sleeve_placement_deltas import documents, world_error
from test_published_single_gather_edits import atomic_table

METHODS = ("declared_current", "contour_only", "update_origins")


def prepare(a):
    plan = a.study / "protocol.json"
    item = read(plan)["roster"][0]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if folder.parent.name != "default_body":
        raise ValueError("Only the registered mean body is supported")
    control = read(a.control / "protocol.json")
    a.sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    installed_body = (
        a.system
        / read(a.system / "system.json")["bodies_default_path"]
        / "mean_all.obj"
    )
    if any(
        digest(path) != control[key]
        for path, key in (
            (a.sim, "solver"),
            (a.texture, "texture"),
            (a.body, "body"),
            (installed_body, "body"),
            (a.control / "release_config.yaml", "settings"),
        )
    ):
        raise ValueError("Different reference solver or assets")
    cfg = load_yaml(a.control / "release_config.yaml")
    cfg["sim"]["config"] = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )
    a.out.mkdir(parents=True, exist_ok=True)
    a.config = a.out / "release_config.yaml"
    if not a.config.exists():
        a.config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if load_yaml(a.config) != cfg:
        raise ValueError("Changed solver settings")
    a.resolution = cfg["sim"]["config"]["resolution_scale"]
    source = a.placement / "r001.csv"
    expected = {r["method"]: float(r["edit_world_mm"]) for r in table(source)}
    if read(a.placement / "protocol.json")["study"] != digest(plan):
        raise ValueError("Different placement study")
    outputs, (_, target) = documents(a.data, item)
    paths = {}
    for method in METHODS:
        _, doc = outputs[method]
        if abs(world_error(doc, target) - expected[method]) > 1e-6:
            raise ValueError("Edited cut differs from the registered action")
        pat = doc["pattern"]
        # Fix meshing enumeration across all three arrangements, including drafts
        # that leave the native position-dependent panel ordering implicit.
        pat["panel_order"] = sorted(pat["panels"])
        pat["stitches"] = sorted(
            pat["stitches"], key=lambda s: json.dumps(s, sort_keys=True)
        )
        doc.setdefault("parameters", {})
        doc.setdefault("parameter_order", [])
        path = a.out / method / (folder.name + "_specification.json")
        path.parent.mkdir(exist_ok=True)
        registered_spec(path, doc, create=True)
        paths[method] = path
    record_json(
        a.out / "protocol.json",
        {
            "rank": 1,
            "stage": "edit",
            "placement": digest(source),
            "cuts": {m: digest(p) for m, p in paths.items()},
            "settings": digest(a.config),
            "solver": digest(a.sim),
            "body": digest(a.body),
            "texture": digest(a.texture),
            "script": digest(Path(__file__)),
            "study": digest(plan),
            "actions": digest(
                Path(__file__).with_name("test_native_sleeve_placement_deltas.py")
            ),
        },
    )
    return paths


def run(a):
    paths = prepare(a)
    if a.prepare_only:
        return
    collider = native_avatar(a.body)
    rows = []
    reference = None
    for method, path in paths.items():
        tracks, quality = curves(path, 0, a, a.sim, False)
        row = {
            "method": method,
            "completed": int(tracks is not None),
            "valid": 0,
            "frame": None,
            "static": None,
            "solver_self": None,
            "solver_body": None,
            "cloth_pairs": None,
            "avatar_pairs": None,
            "inside_vertices": None,
            "left_cap_mm": None,
            "right_cap_mm": None,
        }
        if tracks is not None:
            mesh = Path(read(path.parent / "0/drape.json")["final_mesh"])
            v, f = igl.read_triangle_mesh(str(mesh))
            labels = (
                mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
            )
            hits, _ = inspect(v, f, labels, *collider)
            cloth = intersections(v, f)["triangle_pairs"]
            valid = (
                clean(quality)
                and cloth == hits["avatar_pairs"] == hits["inside_vertices"] == 0
            )
            row.update(
                valid=int(valid),
                frame=quality["frame"],
                static=int(quality["static"]),
                solver_self=quality["self_collisions"],
                solver_body=quality["body_collisions"],
                cloth_pairs=cloth,
                avatar_pairs=hits["avatar_pairs"],
                inside_vertices=hits["inside_vertices"],
            )
            if valid and method == METHODS[0]:
                reference = tracks
            if valid and reference is not None:
                for side in ("left", "right"):
                    names = [f"{side}_sleeve_{half}" for half in ("f", "b")]
                    row[side + "_cap_mm"] = float(
                        np.mean(
                            [curve_distance(tracks[k], reference[k]) for k in names]
                        )
                    )
        rows.append(row)
        atomic_table(a.out / "progress.csv", rows)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "study",
        "placement",
        "control",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
