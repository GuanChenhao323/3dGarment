"""Use measured front/back panel areas to identify either of two simulated equal-length cap sources."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import identify_unfolded_sleeve_cap as unfold
import numpy as np
from edit_matched_cap_intents import read
from identify_equal_length_caps_from_surface import BACK, FRONT, choose, cut_area
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from read_cap_hem_geodesics import decide, measure
from register_paired_sleeve_bodies import load_yaml
from test_released_sleeve_area import area
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import BoxMesh
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def panel_ids(mesh, name):
    p = mesh.panels[name]
    ids = np.array(
        [
            mesh.verts_loc_glob[name, i]
            if i < p.n_stitches
            else p.glob_offset + i - p.n_stitches
            for i in range(len(p.panel_vertices))
        ]
    )
    return ids


def panel_faces(mesh, name):
    return panel_ids(mesh, name)[np.asarray(mesh.panels[name].panel_faces)]


def observe(path, mesh, xyz, faces, base, other, back_area):
    q = read(path / "drape.json")
    final = Path(q["final_mesh"])
    if (
        q["backend"] != "cpu"
        or not q["independent_previous_frame"]
        or not final.resolve().is_relative_to(path.resolve())
    ):
        raise ValueError("Unexpected runtime or mesh path")
    v, f = read_obj(final)
    if not np.array_equal(f, faces) or len(v) != len(xyz):
        raise ValueError("Unmatched material mesh")
    if (path / "registered.json").exists() and read(path / "registered.json")[
        "mesh"
    ] != digest(final):
        raise ValueError("Changed cold output")
    native_faces = {tuple(sorted(t)) for t in f}
    areas = {}
    for name in (FRONT, BACK):
        patch = panel_faces(mesh, name)
        if any(tuple(sorted(t)) not in native_faces for t in patch):
            raise ValueError("Unmatched panel triangle")
        areas[name] = area(v, patch)
    x = areas[FRONT]
    cal = x * back_area / areas[BACK]
    hits = intersections(v, f)["triangle_pairs"]
    return {
        "mesh": digest(final),
        "static": int(q["static"]),
        "triangles": hits,
        "body": q["body_collisions"],
        "self_count": q["self_collisions"],
        "clean": int(
            q["static"] and not (hits or q["body_collisions"] or q["self_collisions"])
        ),
        "original_mm2": base,
        "alternate_mm2": other,
        "front_drape_mm2": x,
        "back_drape_mm2": areas[BACK],
        "calibrated_mm2": cal,
        "surface_guess": choose(x, base, other),
        "calibrated_guess": choose(cal, base, other),
    }


def run(a):
    meta = read(a.drapes / "protocol.json")
    config = a.drapes / "release_config.yaml"
    if digest(config) != meta["config"]:
        raise ValueError("Different solver config")
    resolution = load_yaml(config)["sim"]["config"]["resolution_scale"]
    specs = {}
    for name in ("source", "alternative"):
        (spec,) = (a.drapes / name).glob("*_specification.json")
        if digest(spec) != meta["cuts"][name]:
            raise ValueError("Changed registered candidate")
        specs[name] = spec
    candidates = [load_garmentcode(read(spec)) for spec in specs.values()]
    front = [cut_area(c.panels[FRONT]) for c in candidates]
    back = [cut_area(c.panels[BACK]) for c in candidates]
    if abs(back[0] - back[1]) > 1e-5:
        raise ValueError("Back sleeve was changed")
    rows = []
    meshes = {}
    tapes = {}
    templates = {}
    mapped = {}
    flat = {}
    if a.tapes:
        source_run = Path(read(a.drapes / "source/0/drape.json")["final_mesh"])
        body = source_run.with_name(
            source_run.name.replace("_sim.obj", "_body_measurements.yaml")
        )
        arm = 10 * load_yaml(body)["body"]["arm_length"]

    def collect(path, mesh, chart):
        if a.tapes or a.unfold:
            final = Path(read(path / "drape.json")["final_mesh"])
            pos, _ = read_obj(final)
            patches = {k: pos[panel_ids(mesh, k)] for k in (FRONT, BACK)}
            if a.tapes:
                tapes[len(rows) - 1] = measure(read(specs[chart]), mesh, arm, patches)
            if a.unfold:
                mapped[len(rows) - 1] = unfold.observation(
                    read(specs[chart]), mesh, patches
                )

    for name, spec in specs.items():
        mesh = BoxMesh(str(spec), resolution)
        mesh.load()
        if a.unfold:
            templates[name] = unfold.template(read(spec), mesh)
        if a.tapes:
            flat[name] = measure(read(spec), mesh, arm)
        cold = a.drapes / name
        for start in (0, 1):
            path = cold / str(start)
            if not (path / "drape.json").exists():
                rows.append(
                    {"history": name, "start": start, "mode": "cold", "completed": 0}
                )
                continue
            final = Path(read(path / "drape.json")["final_mesh"])
            box = final.with_name(final.name.replace("_sim.obj", "_boxmesh.obj"))
            xyz, faces = read_obj(box)
            if not np.array_equal(faces, mesh.faces) or not np.allclose(
                xyz, 10 * np.asarray(mesh.vertices), rtol=0, atol=1e-5
            ):
                raise ValueError("Material registration failed")
            rows.append(
                dict(
                    history=name,
                    start=start,
                    mode="cold",
                    completed=1,
                    **observe(path, mesh, xyz, faces, *front, back[0]),
                )
            )
            collect(path, mesh, name)
            if name == "source" and start == 0:
                meshes["source"] = (mesh, xyz, faces)
    if a.restarts:
        common = a.restarts / "released"
        (initial,) = common.glob("*_sim.obj")
        facts = read(common / "metrics.json")
        if digest(initial) != facts["restart_mesh"]:
            raise ValueError("Changed released start")
        for name, path in (
            ("source", a.restarts / "release"),
            ("alternative", a.restarts / "paired_cuts/alternative"),
        ):
            if not (path / "drape.json").exists():
                rows.append(
                    {"history": name, "start": 0, "mode": "common_pose", "completed": 0}
                )
                continue
            report = read(path / "drape.json")
            if (
                report["source_drape_sha256"] != digest(initial)
                or not report["continued"]
            ):
                raise ValueError("Warm states have different starting pose")
            rows.append(
                dict(
                    history=name,
                    start=0,
                    mode="common_pose",
                    completed=1,
                    **observe(path, *meshes["source"], *front, back[0]),
                )
            )
            collect(path, meshes["source"][0], "source")
    for i, value in mapped.items():
        rows[i].update(
            unfold.decide(templates["source"], templates["alternative"], value)
        )
    for i, measured in tapes.items():
        rows[i].update(decide(flat["source"], flat["alternative"], measured))
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "scores.csv"
        save(p, rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("drapes", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--restarts", type=Path)
    p.add_argument("--tapes", action="store_true")
    p.add_argument("--unfold", action="store_true")
    run(p.parse_args())
