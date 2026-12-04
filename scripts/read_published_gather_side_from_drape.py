"""Audit original draped surfaces and test side-area evidence with verified material labels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from audit_frozen_native_side_intents import samples
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from prepare_released_cap_restart import oriented
from pygarment.meshgen.boxmeshgen import BoxMesh
from scipy.spatial import cKDTree
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table

SIDES = ("left", "right")


def size(v, f, labels, side):
    pieces = {side + "_sleeve_f", side + "_sleeve_b"}
    chosen = []
    for tri in f:
        parts = {labels[i] for i in tri if not labels[i].startswith("stitch_")}
        if parts and parts <= pieces:
            chosen.append(tri)
    if not chosen:
        return None
    tris = np.array(chosen)
    positions = v[np.unique(tris)]
    centered = positions - positions.mean(axis=0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    lo, hi = np.quantile(centered @ axis, [0.05, 0.95])
    pts = v[tris]
    area = (
        np.linalg.norm(
            np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0]), axis=1
        ).sum()
        * 0.5
    )
    if hi <= lo or area <= 0:
        return None
    return area, area / (hi - lo) ** 2


def examine(folder, tmp):
    sid = folder.name
    paths = {
        k: folder / (sid + suffix)
        for k, suffix in (
            ("source", "_specification.json"),
            ("box", "_boxmesh.ply"),
            ("pose", "_sim.ply"),
            ("labels", "_sim_segmentation.txt"),
        )
    }
    fingerprints = {k: digest(v) for k, v in paths.items()}
    y, f = igl.read_triangle_mesh(str(paths["box"]))
    z, fz = igl.read_triangle_mesh(str(paths["pose"]))
    if y.shape != z.shape or not np.array_equal(f, fz):
        raise ValueError("Released rest and draped faces differ")
    _, keep, rev = np.unique(
        np.c_[y, z], axis=0, return_index=True, return_inverse=True
    )
    fw = rev.ravel()[f]
    contact = intersections(z[keep], fw)["triangle_pairs"]
    row = {
        "vertices": len(keep),
        "cloth_pairs": contact,
        "verified": 0,
        "status": "unmatched_topology",
    }
    labels = paths["labels"].read_text().splitlines()
    cfg = folder.parent / ("dataset_properties_" + folder.parent.name + ".yaml")
    scale = simulation_settings(cfg)["resolution_scale"]
    fingerprints["settings"] = digest(cfg)
    doc = read(paths["source"])
    pat = doc["pattern"]
    pat["panel_order"] = [s for s in pat["panel_order"] if s is not None]
    sp = tmp / paths["source"].name
    record_json(sp, doc)
    mesh = BoxMesh(str(sp), scale)
    mesh.load()
    x = np.asarray(mesh.vertices)
    nf = np.asarray(mesh.faces)
    if len(keep) != len(x) or len(labels) != len(x):
        return row, {}, fingerprints
    dist, ids = cKDTree(x).query(y[keep], k=2)
    nearest = ids[:, 0]
    if (
        len(set(nearest)) != len(x)
        or dist[:, 0].max() * 10 > 0.01
        or dist[:, 1].min() * 10 <= 0.01
        or not np.array_equal(oriented(nearest[fw]), oriented(nf))
    ):
        return row, {}, fingerprints

    def panel(x):
        return x if isinstance(x, str) and not x.startswith("stitch_") else None

    if [panel(x) for x in mesh.stitch_segmentation] != [panel(x) for x in labels]:
        row["status"] = "unmatched_panel_labels"
        return row, {}, fingerprints
    dest = np.empty_like(x)
    dest[nearest] = z[keep]
    sizes = [size(dest, nf, labels, side) for side in SIDES]
    if any(v is None for v in sizes):
        row["status"] = "unmeasurable_sleeve"
        return row, {}, fingerprints
    row.update(verified=1, status="scored")
    return (
        row,
        dict(zip(("area", "normalized_area"), zip(*sizes, strict=True), strict=True)),
        fingerprints,
    )


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    protocol = read(a.edits / "protocol.json")
    _, src = samples(a.clean)
    bank = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
    }
    cases = protocol["cases"]
    enrolled = sorted({v["rank"] for v in cases.values()})
    if a.first:
        enrolled = enrolled[:1]
    checks = []
    rows = []
    gid_list = list(src)
    fingerprints = {}
    for n in enrolled:
        gid = gid_list[n - 1]
        folder = a.dataset.joinpath(*gid.split("__"))
        with TemporaryDirectory(dir=a.out) as td:
            check, obs, hashes = examine(folder, Path(td))
        c = cases[f"r{n:03}_left"]
        if hashes["source"] != c["source_digest"]:
            raise ValueError("Changed original paper")
        fingerprints[n] = hashes
        checks.append(dict(rank=n, **check))
        for m in ("area", "normalized_area"):
            values = obs.get(m)
            selected = (
                "" if values is None else ("10" if values[0] > values[1] else "01")
            )
            for side in SIDES:
                action = bank.get((n, side, selected), {})
                rows.append(
                    {
                        "rank": n,
                        "damaged_side": side,
                        "source": c["source"],
                        "method": "draped_" + m,
                        "selected": selected,
                        "correct": int(selected == c["source"]),
                        "joint": int(action.get("joint", 0)),
                        "left_value": None if values is None else values[0],
                        "right_value": None if values is None else values[1],
                        "cloth_pairs": check["cloth_pairs"],
                    }
                )
    record_json(
        a.out / "protocol.json",
        {
            "edits": digest(a.edits / "protocol.json"),
            "source": digest(Path(__file__)),
            "materials": fingerprints,
            "ranks": enrolled,
        },
    )
    atomic_table(a.out / "surfaces.csv", checks)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "dataset", "edits", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
