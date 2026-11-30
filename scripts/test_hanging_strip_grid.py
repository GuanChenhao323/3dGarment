"""Isolate resolution and iteration effects on a flat, gravity-loaded cloth strip."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from sewable.pipeline.mesh import GarmentMesh
from sewable.pipeline.xpbd import XPBDConfig, build_constraints
from sewable.pipeline.xpbd_warp import simulate_warp


def strip(spacing):
    y, x = np.mgrid[-480:1:spacing, 0:121:spacing]
    xy = np.column_stack((x.ravel(), y.ravel()))
    nodes = np.arange(len(xy)).reshape(y.shape)
    a, b = nodes[:-1, :-1].ravel(), nodes[:-1, 1:].ravel()
    c, d = nodes[1:, :-1].ravel(), nodes[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    mesh = GarmentMesh(["strip"], xy, np.zeros(len(xy), int), faces, np.zeros(len(faces), int),
                       {}, {}, [], [], x=np.column_stack((xy, np.zeros(len(xy)))))
    return mesh, nodes[-1].tolist(), nodes[0]


def equilibrium(cs):
    links = np.vstack((cs.stretch_idx, cs.shear_idx))
    delta = cs.x0[links[:, 1], :2] - cs.x0[links[:, 0], :2]
    axis = delta / np.linalg.norm(delta, axis=1)[:, None]
    columns = (2 * links[:, :, None] + np.arange(2)).reshape(-1, 4)
    grad = coo_matrix((np.column_stack((-axis, axis)).ravel(),
                       (np.repeat(np.arange(len(links)), 4), columns.ravel())),
                      shape=(len(links), 2 * cs.n)).tocsr()
    k = grad.T @ diags(1 / np.r_[cs.stretch_alpha, cs.shear_alpha]) @ grad
    free = np.repeat(cs.inv_mass > 0, 2)
    force = (cs.mass[:, None] * np.array([[0., -9.81]])).ravel()[free]
    reduced = k[free][:, free].tocsc()
    u = np.zeros(2 * cs.n)
    u[free] = spsolve(reduced, force)
    np.testing.assert_allclose(reduced @ u[free], force, atol=1e-10, rtol=1e-8)
    return 1000 * u.reshape(-1, 2)


def run(out, device):
    rows = []
    for spacing in (20, 10):
        mesh, top, hem = strip(spacing)
        for iterations in (1, 4, 16):
            cfg = XPBDConfig(backend="warp", device=device, iterations=iterations, damping=6.,
                             self_collision=False, frame_cap=241, stop_at_static=False, time_cap_s=600)
            cs = build_constraints(mesh, cfg, top)
            u = equilibrium(cs)
            np.testing.assert_allclose(cs.mass.sum(), .12 * .48 * .15, rtol=1e-7)
            sim = simulate_warp(mesh, None, cfg, pinned=top)
            if sim.frames_simulated != 241:
                raise RuntimeError(f"incomplete time series: {sim.frames_simulated} frames")
            series = {}
            for frame, xyz in zip(sim.frames, sim.positions):
                if frame in (60, 120, 180, 240):
                    series[str(frame)] = float((mesh.x[hem, 1] - xyz[hem, 1]).mean())
            if len(series) != 4 or np.max(np.abs(sim.final[:, 2])) > .001:
                raise ValueError("incomplete samples or nonplanar motion")
            np.testing.assert_allclose(sim.final[top], mesh.x[top], atol=.001)
            row = dict(spacing_mm=spacing, iterations=iterations, mass_g=1000 * cs.mass.sum(),
                       linear_drop_mm=float(-u[hem, 1].mean()), observed_drop_mm=series)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.output, args.device)
