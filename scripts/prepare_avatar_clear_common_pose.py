"""Prepare locally adjusted front-skirt poses and grade garment and avatar triangles independently."""

import argparse
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from audit_published_hem_body_contacts import native_avatar
from continue_equal_length_cap_in_stages import registered_link
from edit_matched_cap_intents import read
from igl.copyleft.cgal import intersect_other
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from prepare_published_hem_warm_start import dump_mesh
from prepare_recovered_drapes import record_json
from test_shared_sleeve_reach_families import save


def normals(v, faces):
    a, b, c = v[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def patch_candidates(x, f, labels, body, bf):
    pairs = intersect_other(x, f, body, bf, detect_only=True)[0]
    incident = np.unique(pairs[:, 0])
    core = np.unique(f[incident])
    if len(incident) != 5 or any(labels[i] != "skirt_front" for i in core):
        raise ValueError("Contact patch has changed")
    front = np.asarray(labels) == "skirt_front"
    w = np.zeros(len(x))
    w[core] = 1
    ring = core
    for depth in range(1, 5):
        touching = np.any(np.isin(f, ring), axis=1)
        possible = np.unique(f[touching])
        ring = possible[(w[possible] == 0) & front[possible]]
        w[ring] = 1 - depth / 5
    directions = dict(
        skirt_normal=normals(x, f[incident]).sum(axis=0),
        body_normal=normals(body, bf[np.unique(pairs[:, 1])]).sum(axis=0),
        **dict(zip(("x", "y", "z"), np.eye(3), strict=True)),
    )
    for offset in (1, 2, 4, 6, 8, 12, 16, 24, 30):
        for key, vec in directions.items():
            norm = np.linalg.norm(vec)
            if norm < 1e-12:
                raise ValueError("Undefined patch direction")
            for sign in (-1, 1):
                yield (
                    offset,
                    f"{key}_{sign:+d}",
                    x + (offset * sign / (10 * norm)) * w[:, None] * vec,
                )


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    proto = read(a.cold / "protocol.json")
    meta = read(a.prepared / "registration.json")
    if (
        not meta["verified"]
        or meta["cold"] != digest(a.cold / "protocol.json")
        or digest(a.body) != proto["body"]
    ):
        raise ValueError("Unverified source or avatar")
    (initial,) = (a.prepared / "source").glob("*_sim.obj")
    reg = read(a.warm / "protocol.json")
    if digest(initial) != reg["pose"]:
        raise ValueError("Different source pose")
    x, f = igl.read_triangle_mesh(str(initial))
    body, bf, ok = native_avatar(a.body)
    if not ok:
        raise ValueError("Avatar must be oriented and closed")

    def distances(v):
        return igl.signed_distance(
            v, body, bf, sign_type=igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )

    s, _, nearest, _ = distances(x)
    ids = np.flatnonzero(s < -1e-6)
    if len(ids) != 2:
        raise ValueError("Changed source penetration")
    labels = Path(read(a.warm / "source/drape.json")["final_mesh"])
    labels = (
        labels.with_name(labels.stem + "_segmentation.txt").read_text().splitlines()
    )
    if len(labels) != len(x) or any(labels[i] != "skirt_front" for i in ids):
        raise ValueError(
            "Original penetrating particles not on the registered front skirt"
        )
    direction = nearest[ids] - x[ids]
    direction /= np.linalg.norm(direction, axis=1)[:, None]

    def vertices():
        for delta in (0.1, 0.5, 1.0, 2.0, 4.0):
            v = x.copy()
            v[ids] = nearest[ids] + delta / 10 * direction
            yield delta, "nearest_outward", v

    trials = []
    chosen = None
    candidates = patch_candidates(x, f, labels, body, bf) if a.patch else vertices()
    edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    if (lengths <= 0).any():
        raise ValueError("Degenerate material edge")
    initial_normals = normals(x, f)
    for delta, mode, v in chain([(0, "original", x)], candidates):
        if chosen is not None and delta > chosen[0]:
            break
        sd = distances(v)[0]
        bc = len(intersect_other(v, f, body, bf, detect_only=True)[0])
        cc = intersections(v, f)["triangle_pairs"]
        penetration = int(np.count_nonzero(sd < -1e-6))
        flips = int(np.sum(np.einsum("ij,ij->i", initial_normals, normals(v, f)) <= 0))
        strain = float(
            np.abs(
                np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1) / lengths - 1
            ).max()
        )
        disp = np.linalg.norm(v - x, axis=1) * 10
        trials.append(
            {
                "offset_mm": delta,
                "direction": mode,
                "inside_vertices": penetration,
                "avatar_pairs": bc,
                "cloth_pairs": cc,
                "flipped_faces": flips,
                "moved_vertices": int(np.count_nonzero(disp)),
                "max_edge_strain": strain,
                "max_displacement_mm": float(disp.max()),
                "inside_depth_mm": max(0, float(-10 * sd.min())),
            }
        )
        if (
            delta
            and not (bc or cc or penetration or flips)
            and (chosen is None or strain < chosen[1])
        ):
            chosen = delta, strain, mode, v
    with TemporaryDirectory(dir=a.out) as td:
        p = Path(td) / "trials.csv"
        save(p, trials)
        p.replace(a.out / "trials.csv")
    if chosen is None:
        return
    delta, strain, mode, v = chosen
    target = a.out / "source"
    target.mkdir(exist_ok=True)
    adjusted = target / initial.name
    if not adjusted.exists():
        dump_mesh(adjusted, v, f)
    vv, ff = igl.read_triangle_mesh(str(adjusted))
    if not np.array_equal(v, vv) or not np.array_equal(f, ff):
        raise ValueError("Pose roundtrip changed")
    for p in initial.parent.iterdir():
        if p != initial:
            registered_link(target / p.name, p)
    for m in proto["cuts"]:
        registered_link(a.out / m, a.prepared / m)
    registered_link(a.out / "cuts.csv", a.prepared / "cuts.csv")
    record_json(
        a.out / "registration.json",
        {
            **meta,
            "pose_correction": {
                "original_registration": digest(a.prepared / "registration.json"),
                "original_pose": digest(initial),
                "corrected_pose": digest(adjusted),
                "body": digest(a.body),
                "verified_interior_count": 2,
                "offset_mm": delta,
                "method": "four-ring tapered front-skirt patch"
                if a.patch
                else "two vertices to nearest outside surface",
                "direction": mode,
                "max_edge_strain": strain,
                "trials": digest(a.out / "trials.csv"),
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cold", "prepared", "warm", "body", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--patch", action="store_true")
    run(p.parse_args())
