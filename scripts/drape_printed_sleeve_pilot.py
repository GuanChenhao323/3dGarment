"""Drape the printable curved samples with the printed seam, support and hem marks."""

import argparse
import json
from pathlib import Path

import numpy as np
import triangle
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from print_paired_sleeve_pilot import HEM, MOUNTS, pattern_geometry

from sewable.pipeline.mesh import GarmentMesh
from sewable.pipeline.xpbd import XPBDConfig, simulate


def arc_nodes(curve, n):
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return np.column_stack(
        [np.interp(np.linspace(0, dist[-1], n + 1), dist, s) for s in curve.T]
    )


def panel(length, receiver, h):
    seam, _, outer, corners = pattern_geometry(length, receiver)
    # Keep every printed quarter at a real seam vertex, with equal arc fractions on both pieces.
    sewing = arc_nodes(seam, 64)
    loop = list(arc_nodes(outer, 64))
    for begin, end in zip(
        np.vstack((outer[-1], corners)), np.vstack((corners, outer[0])), strict=True
    ):
        count = max(1, int(np.ceil(np.linalg.norm(end - begin) / h)))
        loop.extend(np.linspace(begin, end, count + 1)[1:])
    loop = np.asarray(loop[:-1])
    nodes = np.vstack((loop, sewing, MOUNTS)) if receiver else np.vstack((loop, sewing))
    seam_ids = np.arange(len(loop), len(loop) + len(sewing))
    cycle = np.arange(len(loop))
    seg = np.vstack(
        (
            np.column_stack((cycle, np.roll(cycle, -1))),
            np.column_stack((seam_ids[:-1], seam_ids[1:])),
        )
    )
    out = triangle.triangulate(
        {"vertices": nodes, "segments": seg}, f"pq25YYa{h * h / 2:.4f}"
    )
    xy = out["vertices"]
    faces = out["triangles"]
    if not np.array_equal(xy[: len(nodes)], nodes):
        raise ValueError("PSLG reordered registered paper vertices")
    used = set(faces.ravel())
    if not all(int(i) in used for i in range(len(nodes))):
        raise ValueError("Missing printed point")
    actual = np.linalg.norm(np.diff(xy[seam_ids], axis=0), axis=1)
    if max(abs(actual.reshape(4, 16).sum(axis=1) - length / 4)) > 0.05:
        raise ValueError("A sewn quarter exceeds its paper-length tolerance")
    edges = {
        tuple(sorted((int(a), int(b))))
        for f in faces
        for a, b in zip(f, np.roll(f, -1), strict=True)
    }
    if any(tuple(sorted(s)) not in edges for s in seg):
        raise ValueError("Constrained cut or stitch interval changed")
    marks = (
        np.arange(len(nodes) - 3, len(nodes))
        if receiver
        else np.flatnonzero(np.linalg.norm(xy - HEM, axis=1) < 1e-7)
    )
    if len(marks) != (3 if receiver else 1):
        raise ValueError("Missing support or hem center")
    return xy, faces, seam_ids, marks


def sample(length, seed, h):
    rx, rf, rs, pins = panel(200, True, h)
    sx, sf, ss, hem = panel(length, False, h)
    flat = np.vstack((rx, sx))
    mesh = GarmentMesh(
        ["receiver", "cap"],
        flat,
        np.repeat([0, 1], [len(rx), len(sx)]),
        np.vstack((rf, sf + len(rx))),
        np.repeat([0, 1], [len(rf), len(sf)]),
        {},
        {},
        [np.column_stack((rs, ss + len(rx)))],
        [(("receiver", 0), ("cap", 0), False)],
        h,
    )
    rng = np.random.default_rng(seed)
    # Same low-amplitude smooth perturbation function for every geometry at a given start.
    station = np.linspace(10, 200, 21)
    ripple = np.interp(sx[:, 0], station, rng.uniform(-0.5, 0.5, len(station)))
    mesh.x = np.column_stack(
        (flat[:, 0] - 105, flat[:, 1], np.r_[np.zeros(len(rx)), 20 + ripple])
    )
    return mesh, pins, int(hem[0] + len(rx))


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    if a.frames:
        cfg.frame_cap = a.frames
    stamp = {
        f: digest(Path(__file__).with_name(f))
        for f in (
            "drape_printed_sleeve_pilot.py",
            "print_paired_sleeve_pilot.py",
            "plot_seam_history_example.py",
        )
    }
    for component in ("mesh.py", "xpbd.py", "xpbd_warp.py"):
        stamp[component] = digest(
            Path(__file__).resolve().parents[1] / "sewable/pipeline" / component
        )
    record_json(
        a.out / "protocol.json",
        {
            "files": stamp,
            "config": digest(a.config),
            "spacing": a.spacing,
            "frame_cap": cfg.frame_cap,
            "lengths": [200, 220, 240, 264],
            "starts": [0, 1],
            "measurement": "hem drop and signed forward depth relative to the center support; both starts, all lengths",
        },
    )
    protocol = digest(a.out / "protocol.json")
    for seed in (0, 1):
        for length in (200, 220, 240, 264):
            dest = a.out / f"cap{length}_start{seed}.json"
            if dest.exists():
                row = json.loads(dest.read_text())
                if (row["protocol"], row["seed"], row["length"]) != (
                    protocol,
                    seed,
                    length,
                ):
                    raise ValueError("Different completed solve")
                continue
            mesh, pins, hem = sample(length, seed, a.spacing)
            result = simulate(mesh, None, cfg, pinned=pins.tolist())
            xyz = result.final
            if (
                not np.isfinite(xyz).all()
                or np.max(abs(xyz[pins] - mesh.x[pins])) > 0.01
            ):
                raise ValueError("Nonfinite drape or moved frame support")
            diff = xyz[hem] - xyz[pins[1]]
            row = {
                "protocol": protocol,
                "seed": seed,
                "length": length,
                "drop_mm": float(-diff[1]),
                "depth_mm": float(diff[2]),
                "lateral_mm": float(diff[0]),
                "vertices": len(xyz),
                "faces": len(mesh.faces),
                "summary": result.summary(),
            }
            record_json(dest, row)
            if a.first_only:
                return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--spacing", type=float, default=8.0)
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--first-only", action="store_true")
    a = p.parse_args()
    if a.spacing <= 0 or a.frames < 0:
        p.error("Expected positive spacing and a nonnegative frame limit")
    run(a)
