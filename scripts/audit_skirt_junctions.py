"""Check which interface samples exceed 3 mm and how XPBD constrains them."""

import argparse
import csv
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from localize_skirt_support import LOCK
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from transfer_role_motion import index, reconstruct
from waist_motion_control import ARMS, HOST, REF, opening

from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints

LOCAL = "64c488e8c422fa68f63d81e4cd1860028387ff436eb456261d3c3bbcfa1a84d4"


def classify(mesh, cs, x):
    ids = opening(mesh)[0]
    band = np.isin(mesh.vertex_panel, np.unique(mesh.vertex_panel[ids]))
    endpoint = np.concatenate([np.arange(len(v)) for v in mesh.seam_pairs])
    size = np.concatenate([np.full(len(v), len(v)) for v in mesh.seam_pairs])
    raw = np.vstack(mesh.seam_pairs)
    mask = raw[:, 0] != raw[:, 1]
    np.testing.assert_array_equal(raw[mask], cs.sew_idx)
    rows = cs.sew_idx
    join = band[rows].sum(1) == 1
    distance = np.minimum(endpoint, size - 1 - endpoint)[mask]
    degrees = np.bincount(cs.node)
    volume = degrees[cs.node[rows[:, 0]]]
    gap = np.linalg.norm(x[rows[:, 0]] - x[rows[:, 1]], axis=1)
    bad = join & (gap > 3.0)
    return {
        "join_pairs": int(join.sum()),
        "join_over": int(bad.sum()),
        "join_um": round(max(gap[join]) * 1000),
        "over_nodes": len(np.unique(cs.node[rows[bad, 0]])),
        "endpoints": int((join & (distance == 0)).sum()),
        "end_over": int((bad & (distance == 0)).sum()),
        "next_over": int((bad & (distance == 1)).sum()),
        "deep_over": int((bad & (distance > 1)).sum()),
        "multi": int((join & (volume > 2)).sum()),
        "multi_over": int((bad & (volume > 2)).sum()),
        "fixture_over": int(np.isin(rows[bad], ids).any(axis=1).sum()),
        "other_um": round(1000 * max(gap[join & (volume == 2)], default=0.0)),
    }


def run(root, paired, refs, published):
    src, _, _ = index(root)
    base = root / "skirt_support"
    m, f = inputs(base, "all", "waist_motion_control")
    loc = root / "skirt_local"
    inputs(loc, "all", "localize_skirt_support")
    a, _ = inputs(root / "motion_assembly", "all", "assemble_role_motion")
    b, _ = inputs(root / "motion_control", "all", "control_role_motion")
    if (
        digest(loc / "all/done.json") != LOCAL
        or digest(base / "all/done.json") != LOCK
        or digest(root / "motion_assembly/all/done.json") != HOST
        or digest(root / "motion_control/all/done.json") != REF
        or digest(paired / "paired.json") != b["paired"]
        or digest(refs) != b["refs"]
        or any(
            digest(Path("sewable") / (k + ".py")) != v for k, v in a["modules"].items()
        )
    ):
        raise ValueError("Changed input")
    cfg = XPBDConfig.from_dict(a["config"])
    with (loc / "all/skirtlocal_failures.csv").open() as stream:
        old = {(r["arm"], r["avatar"]): r for r in csv.DictReader(stream)}
    cases, _ = reconstruct(root, src, a["rank"])
    designs = {"reference": reference(cohort(paired, refs)[a["rank"] - 1])[0]}
    designs.update({k: cases[tuple(k.split("_"))][0] for k in ARMS[1:]})
    table = []
    for arm, p in designs.items():
        mesh = mesh_pattern(p, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, p)
        cs = build_constraints(mesh, cfg)
        for avatar in ("capsule", "mean"):
            path = f"{arm}_{avatar}_held/states.npz"
            if digest(base / path) != f[path]:
                raise ValueError("Changed trajectory")
            with np.load(base / path) as data:
                np.testing.assert_array_equal(mesh.x, data["start"])
                row = classify(mesh, cs, data["final"])
            if any(
                row[k] != int(old[arm, avatar][k])
                for k in ("join_pairs", "join_over", "join_um")
            ):
                raise ValueError("Gap mismatch")
            table.append(dict(arm=arm, avatar=avatar, **row))
    name = "skirtjunction_samples.csv"
    dest = root / "skirt_junction"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "parent": LOCAL,
        "helpers": {
            **m["helpers"],
            **signature(("waist_motion_control", "localize_skirt_support")),
        },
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
