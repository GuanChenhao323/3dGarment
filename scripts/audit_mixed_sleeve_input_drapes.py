"""Check self-contact and avatar penetration of the exact drapes used as input evidence."""

import argparse
from pathlib import Path

import igl
import numpy as np
from audit_published_hem_body_contacts import inspect, native_avatar
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def run(a):
    plan = a.cohort / "protocol.json"
    identity = "enrollment" if a.published_head else "cohort"
    if read(a.likelihood / "protocol.json")[identity] != digest(plan):
        raise ValueError("Unmatched enrolled cohort")
    body = native_avatar(a.avatar)
    if not body[2]:
        raise ValueError("Open or inconsistently oriented body collider")
    ref = load_yaml(a.avatar.with_suffix(".yaml"))["body"]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        dict(
            cohort=digest(plan),
            avatar=digest(a.avatar),
            evidence=digest(a.likelihood / "protocol.json"),
            implementation=digest(Path(__file__)),
        ),
    )
    rows = []
    for n, item in enumerate(read(plan)["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        sample = a.data.joinpath(*item["gid"].split("__"))
        sid = sample.name
        pose = sample / (sid + "_sim.ply")
        suffix = ".json" if a.published_head else "_measurements.json"
        received = read(a.likelihood / f"r{n:03}{suffix}")["surface"]
        if digest(pose) != received:
            raise ValueError("CAD policy used a different draped surface")
        if not dest.exists():
            cfg = simulation_settings(
                sample.parent / "dataset_properties_default_body.yaml"
            )
            actual = load_yaml(sample / (sid + "_body_measurements.yaml"))["body"]
            if (
                sample.parent.name != "default_body"
                or cfg["options"]["enable_body_smoothing"]
                or any(
                    actual[k] != ref[k]
                    for k in (
                        "height",
                        "waist",
                        "wrist",
                        "arm_pose_angle",
                        "arm_length",
                    )
                )
            ):
                raise ValueError("Unverified source avatar")
            rest = sample / (sid + "_boxmesh.ply")
            rv, rf = igl.read_triangle_mesh(str(rest))
            v, f = igl.read_triangle_mesh(str(pose))
            if rv.shape != v.shape or not np.array_equal(rf, f):
                raise ValueError("Unmatched rest and draped material")
            _, keep, inv = np.unique(
                np.c_[rv, v], axis=0, return_index=True, return_inverse=True
            )
            v, f = v[keep], inv.ravel()[f]
            hits, _ = inspect(v, f, ["garment"] * len(v), *body)
            cloth = intersections(v, f)["triangle_pairs"]
            valid = int(cloth == hits["avatar_pairs"] == hits["inside_vertices"] == 0)
            atomic_table(
                dest,
                [
                    dict(
                        rank=n,
                        source_mask=item["mask"],
                        vertices=len(v),
                        cloth_pairs=cloth,
                        avatar_pairs=hits["avatar_pairs"],
                        inside_vertices=hits["inside_vertices"],
                        deepest_mm=hits["deepest_mm"],
                        valid=valid,
                        rest=digest(rest),
                        pose=received,
                    )
                ],
            )
        (row,) = table(dest)
        if row["pose"] != received:
            raise ValueError("Stale saved audit")
        rows.append(row)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "likelihood", "avatar", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--published-head",
        action="store_true",
        help="Verify input mesh hashes against the registered official network run.",
    )
    run(p.parse_args())
