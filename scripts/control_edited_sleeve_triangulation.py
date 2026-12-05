"""Hold material triangulation fixed while cold-assembling the rounding interventions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from calibrate_full_sleeve_edges import ordered_curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from native_drape_continuation import EditedBoxMesh
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from restore_marked_sleeve_curves import cap_refs
from score_released_routed_seams import curve_distance, registered_curves
from test_published_single_gather_edits import atomic_table
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def run(a):
    controls = a.assembly / "rounding_controls/protocol.json"
    p = read(controls)
    study = read(a.assembly / "protocol.json")
    cfg = a.assembly / "release_config.yaml"
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    archived = read(a.reference / "protocol.json")
    if (
        p["assembly"] != digest(a.assembly / "protocol.json")
        or study["settings"] != digest(cfg)
        or study["reference"] != digest(a.reference / "protocol.json")
        or archived["solver"] != digest(sim)
        or archived["texture"] != digest(a.texture)
        or archived["body"] != digest(a.body)
        or digest(
            a.system
            / read(a.system / "system.json")["bodies_default_path"]
            / "mean_all.obj"
        )
        != digest(a.body)
    ):
        raise ValueError("Different simulation, material, avatar or CAD interventions")
    runs = {r["method"]: r for r in p["runs"]}
    order = (
        "target",
        "exact_round_trip",
        "both_rounded",
        "left_rounded",
        "right_rounded",
    )
    if set(order) != set(runs):
        raise ValueError("Expected the complete rounding factorial and direct target")
    target_dir = a.assembly / "cuts" / runs["target"]["cut"]
    anchor = Path(read(target_dir / "0/drape.json")["final_mesh"])
    if digest(anchor) != read(target_dir / "0/registered.json")["mesh"]:
        raise ValueError("Different material reference")
    (original,) = target_dir.glob("*_specification.json")
    source = anchor.with_name(original.name)
    if read(source) != read(original):
        raise ValueError("Archived material mesh describes a different cut")
    rest = anchor.with_name(anchor.name.replace("_sim.obj", "_boxmesh.obj"))
    resolution = load_yaml(cfg)["sim"]["config"]["resolution_scale"]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "controls": digest(controls),
            "source": digest(source),
            "material": digest(rest),
            "anchor": digest(anchor),
            "solver": digest(sim),
            "settings": digest(cfg),
            "remapper": digest(
                Path(__file__).with_name("native_drape_continuation.py")
            ),
            "code": digest(Path(__file__)),
            "cold": True,
            "order": list(order),
            "reference": runs["target"]["cut"],
        },
    )
    points, faces = read_obj(rest)
    edges = {
        tuple(sorted((int(t[i]), int(t[(i + 1) % 3])))) for t in faces for i in range(3)
    }
    pat = load_garmentcode(read(source))
    roles = {}
    for name, (_, i) in cap_refs(pat).items():
        panel = pat.panels[name]
        roles[name] = (
            name,
            len(panel.edges) - 1 - i if panel.meta.get("reversed") else i,
        )
    knots = ordered_curves(source, resolution, roles)
    avatar = native_avatar(a.body)
    panel_rows, rows = [], []
    target_curves = None
    for method in order:
        entry = runs[method]
        spec = a.assembly / "cuts" / entry["cut"] / original.name
        m = EditedBoxMesh(spec, resolution, source)
        m.load()
        m.verify(rest, anchor)
        deltas = np.linalg.norm(
            10 * (np.asarray(m.vertices) - np.asarray(m.source_mesh.vertices)), axis=1
        )
        panel_rows.append(
            {
                "rank": entry["rank"],
                "method": method,
                "vertices": len(m.vertices),
                "faces": len(m.faces),
                "remapped_panels": len(m.panel_quality),
                "max_rest_delta_mm": float(deltas.max()),
            }
        )
        atomic_table(a.out / "material.csv", panel_rows)
        if a.prepare_only:
            continue
        dest = a.out / method
        dest.mkdir(exist_ok=True)
        result = dest / "drape.json"
        failure = dest / "failure.json"
        if not result.exists() and not failure.exists():
            with (dest / "solver.log").open("a") as log:
                cmd = [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(spec),
                    "--out",
                    str(dest),
                    "--config",
                    str(cfg),
                    "--texture",
                    str(a.texture),
                    "--source-drape",
                    str(anchor),
                ]
                status = subprocess.run(
                    cmd,
                    cwd=a.system,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
            if status:
                record_json(
                    failure, {"returncode": status, "log": digest(dest / "solver.log")}
                )
        row = {
            "rank": entry["rank"],
            "method": method,
            "paper_mm": entry["paper_mm"],
            "completed": int(result.exists()),
            "valid": 0,
            "static": None,
            "solver_self": None,
            "solver_body": None,
            "cloth_pairs": None,
            "avatar_pairs": None,
            "inside_vertices": None,
            "left_cap_mm": None,
            "right_cap_mm": None,
        }
        if result.exists():
            report = read(result)
            mesh = Path(report["final_mesh"])
            if (
                report["backend"] != "cpu"
                or report["continued"]
                or not report["independent_previous_frame"]
                or report["source_drape_sha256"] != digest(anchor)
                or not mesh.resolve().is_relative_to(dest.resolve())
            ):
                raise ValueError("Unexpected solver state or material source")
            xyz, ff = read_obj(mesh)
            if (
                len(xyz) != len(points)
                or not np.array_equal(ff, faces)
                or report["particles"] != len(points)
            ):
                raise ValueError("Lost common material indices")
            v, f = igl.read_triangle_mesh(str(mesh))
            labels = (
                mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
            )
            body, _ = inspect(v, f, labels, *avatar)
            cloth = intersections(v, f)["triangle_pairs"]
            valid = bool(
                clean(report)
                and cloth == body["avatar_pairs"] == body["inside_vertices"] == 0
            )
            row.update(
                valid=int(valid),
                static=int(report["static"]),
                solver_self=report["self_collisions"],
                solver_body=report["body_collisions"],
                cloth_pairs=cloth,
                avatar_pairs=body["avatar_pairs"],
                inside_vertices=body["inside_vertices"],
            )
            if valid:
                curves, miss = registered_curves(points, xyz, edges, knots)
                if miss or len(curves) != 4:
                    raise ValueError("Missing corresponding sleeve curves")
                if method == "target":
                    target_curves = curves
                if target_curves is not None:
                    for side in ("left", "right"):
                        row[side + "_cap_mm"] = float(
                            np.mean(
                                [
                                    curve_distance(curves[k], target_curves[k])
                                    for k in (side + "_sleeve_f", side + "_sleeve_b")
                                ]
                            )
                        )
        rows.append(row)
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("assembly", "reference", "system", "body", "texture", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--prepare-only", action="store_true")
    run(ap.parse_args())
