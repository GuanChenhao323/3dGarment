"""Locate cloth crossings while closing the printable 220 mm gathered cap."""

import argparse
from pathlib import Path

import numpy as np
from drape_printed_sleeve_pilot import arc_nodes, sample
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from print_paired_sleeve_pilot import pattern_geometry
from scipy.optimize import brentq

from sewable.pipeline.xpbd import (
    XPBDConfig,
    build_constraints,
    seam_alignment,
    self_intersecting_edges,
    simulate,
)


def locate(mesh, xyz, nodes):
    crossed = self_intersecting_edges(xyz, mesh.faces, nodes)
    out = {"all": len(crossed), "receiver": 0, "cap": 0, "far_from_stitch": 0}
    for pl, key in enumerate(("receiver", "cap")):
        sel = (
            crossed[mesh.vertex_panel[crossed[:, 0]] == pl] if len(crossed) else crossed
        )
        out[key] = len(sel)
        if len(sel):
            mid = mesh.rest_2d[sel].mean(axis=1)
            sewing = mesh.rest_2d[mesh.seam_pairs[0][:, pl]]
            # Distance to nearest line segment in the original material coordinates.
            start = sewing[:-1]
            tangent = np.diff(sewing, axis=0)
            d = mid[:, None, :] - start
            t = np.clip(
                (d * tangent).sum(axis=2) / (tangent * tangent).sum(axis=1), 0, 1
            )
            nearest = np.linalg.norm(d - t[:, :, None] * tangent, axis=2).min(axis=1)
            out["far_from_stitch"] += int((nearest > 12).sum())
    return out


def assemble(mesh, length, mode):
    if mode == "flat20":
        return
    sel = mesh.vertex_panel == 1
    mesh.x[sel, 2] -= 17
    if mode == "flat3":
        return
    native = pattern_geometry(length, False)[0]
    receiver = arc_nodes(pattern_geometry(200, True)[0], 4096)
    u = np.linspace(0, 1, len(receiver))
    wave = 1 - np.cos(8 * np.pi * u)

    def folded(a):
        curve = np.column_stack((receiver, a * wave))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        return curve, s

    amplitude = (
        brentq(lambda a: folded(a)[1][-1] - length, 0, 30) if mode == "wave3" else 0
    )
    curve, s = folded(amplitude)
    cap_arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(native, axis=0), axis=1))]
    xy = mesh.rest_2d[sel]
    f = np.interp(xy[:, 0], native[:, 0], cap_arc / cap_arc[-1])
    dst = np.column_stack([np.interp(f, s / s[-1], coords) for coords in curve.T])
    orig = np.column_stack(
        [np.interp(f, cap_arc / cap_arc[-1], coords) for coords in native.T]
    )
    weight = np.clip(1 - np.maximum(0, orig[:, 1] - xy[:, 1]) / 60, 0, 1)
    mesh.x[sel] += np.column_stack((dst[:, :2] - orig, dst[:, 2])) * weight[:, None]


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    control = read(a.prior / f"cap{a.length}_start{a.seed}.json")
    base = read(a.prior / "protocol.json")
    if (
        control["protocol"] != digest(a.prior / "protocol.json")
        or base["config"] != digest(a.config)
        or base["spacing"] != 8
    ):
        raise ValueError("Different cloth or mesh")
    stamp = {
        "code": digest(Path(__file__)),
        "prior": control["protocol"],
        "length": a.length,
        "seed": a.seed,
    }
    record_json(a.out / "protocol.json", stamp)
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    for mode in ("flat20", "flat3", "aligned3", "wave3"):
        dest = a.out / f"{mode}.json"
        if dest.exists():
            if read(dest)["protocol"] != digest(a.out / "protocol.json"):
                raise ValueError("Wrong resumed basting trial")
            continue
        mesh, pins, hem = sample(a.length, a.seed, 8.0)
        assemble(mesh, a.length, mode)
        nodes = build_constraints(mesh, cfg, pins.tolist()).node
        trace = {}

        def capture(frame, xyz, info, mesh=mesh, nodes=nodes, trace=trace):
            if frame in (-1, 0, 5, 20, 39, 59):
                trace[str(frame)] = {
                    **locate(mesh, xyz, nodes),
                    "gap_mm": seam_alignment(xyz, mesh)[1][0],
                }
            return False

        capture(-1, mesh.x, {})
        res = simulate(mesh, None, cfg, pinned=pins.tolist(), callback=capture)
        last = locate(mesh, res.final, nodes)
        if last["all"] != res.penetration["self_intersecting_edges"]:
            raise ValueError("Different crossing count")
        delta = res.final[hem] - res.final[pins[1]]
        if mode == "flat20" and (
            abs(delta[1] + control["drop_mm"]) > 0.01
            or abs(delta[2] - control["depth_mm"]) > 0.01
            or last["all"]
            != control["summary"]["penetration"]["self_intersecting_edges"]
        ):
            raise ValueError("Original cold start failed to replay")
        record_json(
            dest,
            {
                "protocol": digest(a.out / "protocol.json"),
                "mode": mode,
                "trace": trace,
                "last": last,
                "drop_mm": float(-delta[1]),
                "depth_mm": float(delta[2]),
                "summary": res.summary(),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prior", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--length", type=int, choices=(220, 240, 264), default=220)
    p.add_argument("--seed", type=int, choices=(0, 1), default=0)
    run(p.parse_args())
