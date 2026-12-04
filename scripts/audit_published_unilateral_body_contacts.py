"""Verify source-body intersections on all sixteen originally unilateral validation garments."""

import argparse
from pathlib import Path

import igl
import numpy as np
from audit_frozen_native_side_intents import samples
from audit_published_hem_body_contacts import inspect, native_avatar
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    _, records = samples(a.clean)
    source = read(a.edits / "protocol.json")["cases"]
    surface_prot = read(a.surfaces / "protocol.json")
    checked = {int(r["rank"]): r for r in table(a.surfaces / "surfaces.csv")}
    body_dir = a.system / Path(read(a.system / "system.json")["bodies_default_path"])
    avatar = body_dir / "mean_all.obj"
    ref = load_yaml(body_dir / "mean_all.yaml")["body"]
    if digest(avatar) != read(a.control / "protocol.json")["body"] or surface_prot[
        "edits"
    ] != digest(a.edits / "protocol.json"):
        raise ValueError("Collider or source enrollment changed")
    bv, bf, oriented = native_avatar(avatar)
    if not oriented:
        raise ValueError("Signed inside test requires an oriented closed avatar")
    out = []
    materials = {}
    for rank, gid in enumerate(records, 1):
        if rank not in checked or a.first and out:
            continue
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        cfg = folder.parent / "dataset_properties_default_body.yaml"
        meas = folder / (sid + "_body_measurements.yaml")
        actual = load_yaml(meas)["body"]
        if (
            folder.parent.name != "default_body"
            or simulation_settings(cfg)["options"]["enable_body_smoothing"]
            or any(
                actual[k] != ref[k]
                for k in ("height", "waist", "wrist", "arm_pose_angle", "arm_length")
            )
        ):
            raise ValueError("Unverified source avatar")
        cuts = surface_prot["materials"][str(rank)]
        rest = folder / (sid + "_boxmesh.ply")
        pose = folder / (sid + "_sim.ply")
        if (
            cuts["box"] != digest(rest)
            or cuts["pose"] != digest(pose)
            or cuts["settings"] != digest(cfg)
        ):
            raise ValueError("Surface or setup changed")
        y, fy = igl.read_triangle_mesh(str(rest))
        z, fz = igl.read_triangle_mesh(str(pose))
        if y.shape != z.shape or not np.array_equal(fy, fz):
            raise ValueError("Rest and drape topologies differ")
        _, keep, inv = np.unique(
            np.c_[y, z], axis=0, return_index=True, return_inverse=True
        )
        xyz, faces = z[keep], inv.ravel()[fz]
        contacts, _ = inspect(xyz, faces, ["garment"] * len(xyz), bv, bf, oriented)
        count = intersections(xyz, faces)["triangle_pairs"]
        if int(checked[rank]["cloth_pairs"]) != count or int(
            checked[rank]["vertices"]
        ) != len(xyz):
            raise ValueError("Published cloth quality changed")
        c = source[f"r{rank:03}_left"]
        out.append(
            {
                "rank": rank,
                "source": c["source"],
                "vertices": len(xyz),
                "cloth_pairs": count,
                "avatar_pairs": contacts["avatar_pairs"],
                "inside_vertices": contacts["inside_vertices"],
                "deepest_mm": contacts["deepest_mm"],
                "valid": int(
                    count == 0
                    and contacts["avatar_pairs"] == contacts["inside_vertices"] == 0
                ),
            }
        )
        materials[rank] = {"body_measurements": digest(meas), "pose": cuts["pose"]}
    if not a.first and len(out) != len(checked):
        raise ValueError("Incomplete cohort")
    record_json(
        a.out / "protocol.json",
        {
            "surfaces": digest(a.surfaces / "protocol.json"),
            "edits": digest(a.edits / "protocol.json"),
            "body": digest(avatar),
            "source": digest(Path(__file__)),
            "materials": materials,
        },
    )
    atomic_table(a.out / "scores.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "dataset", "edits", "surfaces", "system", "control", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
