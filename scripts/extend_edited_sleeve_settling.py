"""Extend the solver horizon for the source-equivalent edit that ended in motion on garment 309."""

import argparse
import shutil
from pathlib import Path

import igl
import numpy as np
import yaml
from audit_published_hem_body_contacts import inspect, native_avatar
from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def run(a):
    proto = read(a.assembly / "protocol.json")
    oldcfg = a.assembly / "release_config.yaml"
    solver = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    for k, p in (
        ("solver", solver),
        ("body", a.body),
        ("texture", a.texture),
        ("settings", oldcfg),
    ):
        if digest(p) != proto[k]:
            raise ValueError("Different source solver or resources")
    (route,) = [
        r
        for r in table(a.assembly / "scores.csv")
        if r["step"] == "edit"
        and r["method"] == "source_model"
        and r["changed"] == "right"
        and r["rank"] == "309"
    ]
    if (
        route["valid_reference"] != "1"
        or route["valid_candidate"] != "0"
        or route["paper_pass"] != "1"
    ):
        raise ValueError("Missing registered control")
    old = a.assembly / "cuts" / route["cut"]
    ref = a.assembly / "cuts" / route["reference"]
    (original,) = old.glob("*_specification.json")
    (reference,) = ref.glob("*_specification.json")
    previous = read(old / "0/drape.json")
    settings = load_yaml(oldcfg)
    cfg = settings["sim"]["config"]
    if (
        previous["static"]
        or previous["frame"] != cfg["max_sim_steps"] - 1
        or cfg["max_sim_steps"] != 2400
    ):
        raise ValueError("Different original stopping condition")
    a.out.mkdir(parents=True, exist_ok=True)
    a.config = a.out / "extended.yaml"
    cfg["max_sim_steps"] = 4800
    cfg["max_sim_time"] = 7200
    a.resolution = cfg["resolution_scale"]
    if not a.config.exists():
        a.config.write_text(yaml.safe_dump(settings, sort_keys=False))
    if load_yaml(a.config) != settings:
        raise ValueError("Different extension")
    path = a.out / original.name
    if not path.exists():
        shutil.copyfile(original, path)
    if digest(path) != digest(original):
        raise ValueError("Changed candidate")
    record_json(
        a.out / "protocol.json",
        dict(
            archive=digest(a.assembly / "scores.csv"),
            previous=digest(old / "0/drape.json"),
            reference=digest(ref / "0/drape.json"),
            settings=digest(a.config),
            spec=digest(path),
            script=digest(Path(__file__)),
        ),
    )
    if a.prepare_only:
        return
    tracks, q = curves(path, 0, a, solver, False)
    result = dict(
        completed=int(tracks is not None),
        matched_initial_mesh=0,
        frame=None,
        static=None,
        moving_vertices=None,
        cloth_pairs=None,
        avatar_pairs=None,
        inside_vertices=None,
        valid=0,
        left_mm=None,
        right_mm=None,
    )
    if tracks is not None:
        rep = read(a.out / "0/drape.json")
        mesh = Path(rep["final_mesh"])
        boxname = path.name.replace("_specification.json", "_boxmesh.obj")
        current = igl.read_triangle_mesh(str(mesh.with_name(boxname)))
        before = igl.read_triangle_mesh(
            str(Path(previous["final_mesh"]).with_name(boxname))
        )
        match = all(np.array_equal(x, y) for x, y in zip(current, before, strict=True))
        v, f = igl.read_triangle_mesh(str(mesh))
        labels = (
            mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
        )
        contacts, _ = inspect(v, f, labels, *native_avatar(a.body))
        cloth = intersections(v, f)["triangle_pairs"]
        valid = (
            match
            and clean(q)
            and cloth == contacts["avatar_pairs"] == contacts["inside_vertices"] == 0
        )
        result.update(
            matched_initial_mesh=int(match),
            frame=rep["frame"],
            static=int(rep["static"]),
            moving_vertices=rep["moving_vertices"],
            cloth_pairs=cloth,
            avatar_pairs=contacts["avatar_pairs"],
            inside_vertices=contacts["inside_vertices"],
            valid=int(valid),
        )
        if valid:
            ref_tracks, ref_q = curves(reference, 0, a, solver, True)
            if not clean(ref_q):
                raise ValueError("Changed reference outcome")
            for side in ("left", "right"):
                names = [f"{side}_sleeve_{h}" for h in ("f", "b")]
                result[side + "_mm"] = float(
                    np.mean([curve_distance(tracks[k], ref_tracks[k]) for k in names])
                )
    atomic_table(a.out / "scores.csv", [result])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("assembly", "system", "body", "texture", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
