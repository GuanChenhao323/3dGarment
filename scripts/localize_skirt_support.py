"""Locate residual gap and intersection failures in the eight supported skirts."""

import argparse
import csv
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import nonlocal_hits
from direct_gather_mode import finish
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from transfer_role_motion import index, reconstruct
from waist_motion_control import ARMS, HOST, REF, opening

from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints

LOCK = "44733da1515abb6804b3ee2c92fdccb8b27e9f87b616321a8c9d91f8fd4c7db7"


def localize(mesh, x, nodes):
    from igl.copyleft.cgal import remesh_self_intersections

    waist = set(mesh.vertex_panel[opening(mesh)[0]])
    if not 0 < len(waist) < len(mesh.panel_names):
        raise ValueError("No distinct waistband")
    band = np.isin(mesh.vertex_panel, sorted(waist))
    _, _, pairs, _, _ = remesh_self_intersections(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(mesh.faces, dtype=np.int32),
        detect_only=True,
    )
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    pairs = pairs[nonlocal_hits(mesh.faces, nodes, pairs)]
    f = mesh.faces[pairs, 0]
    groups = band[f].sum(1)
    same = mesh.vertex_panel[f[:, 0]] == mesh.vertex_panel[f[:, 1]]
    seam = mesh.all_seam_pairs()
    seam = seam[seam[:, 0] != seam[:, 1]]
    cat = band[seam].sum(1)
    gaps = np.linalg.norm(x[seam[:, 0]] - x[seam[:, 1]], axis=1)
    out = {
        "remote": len(f),
        "gap_um": round(1000 * max(gaps)),
        "same_panel": int(same.sum()),
    }
    for i, label in enumerate(("lower", "join", "band")):
        select = cat == i
        out.update(
            {
                label + "_hits": int((groups == i).sum()),
                label + "_pairs": int(select.sum()),
                label + "_over": int((gaps[select] > 3.0).sum()),
                label + "_um": round(1000 * max(gaps[select], default=0.0)),
            }
        )
    return out


def run(root, paired, refs, published):
    src, _, _ = index(root)
    base = root / "skirt_support"
    m, f = inputs(base, "all", "waist_motion_control")
    a, _ = inputs(root / "motion_assembly", "all", "assemble_role_motion")
    b, _ = inputs(root / "motion_control", "all", "control_role_motion")
    if (
        digest(base / "all/done.json") != LOCK
        or digest(root / "motion_assembly/all/done.json") != HOST
        or digest(root / "motion_control/all/done.json") != REF
        or digest(paired / "paired.json") != b["paired"]
        or digest(refs) != b["refs"]
        or any(
            digest(Path("sewable") / (k + ".py")) != v for k, v in a["modules"].items()
        )
    ):
        raise ValueError("Source mismatch")
    with (base / "all/skirtcontrol_final.csv").open() as stream:
        old = {
            (r["arm"], r["avatar"]): r
            for r in csv.DictReader(stream)
            if r["support"] == "held"
        }
    cfg = XPBDConfig.from_dict(a["config"])
    cases, _ = reconstruct(root, src, a["rank"])
    designs = {"reference": reference(cohort(paired, refs)[a["rank"] - 1])[0]}
    designs.update({k: cases[tuple(k.split("_"))][0] for k in ARMS[1:]})
    table = []
    for arm, p in designs.items():
        mesh = mesh_pattern(p, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, p)
        nodes = build_constraints(mesh, cfg).node
        for avatar in ("capsule", "mean"):
            path = f"{arm}_{avatar}_held/states.npz"
            if digest(base / path) != f[path]:
                raise ValueError("Changed trajectory")
            with np.load(base / path) as data:
                for k, v in (
                    ("start", mesh.x),
                    ("faces", mesh.faces),
                    ("rest", mesh.rest_2d),
                    ("vertex_panel", mesh.vertex_panel),
                ):
                    np.testing.assert_array_equal(data[k], v)
                row = localize(mesh, data["final"], nodes)
            if any(row[k] != int(old[arm, avatar][k]) for k in ("remote", "gap_um")):
                raise ValueError("Mismatch")
            table.append(dict(arm=arm, avatar=avatar, **row))
    name = "skirtlocal_failures.csv"
    dest = root / "skirt_local"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "parent": LOCK,
        "helpers": {**m["helpers"], **signature(("waist_motion_control",))},
    }
    if published:
        prior, _ = inputs(dest, "all", Path(__file__).stem)
        if (
            prior != meta
            or not render(table)
            == (dest / "all" / name).read_bytes()
            == (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Published values differ")
    else:
        dest.mkdir(exist_ok=True)
        record_json(dest / "protocol.json", meta)
        finish(dest, "all", {}, {name: table})
    print(name, digest(dest / "all" / name))
    print(digest(dest / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
