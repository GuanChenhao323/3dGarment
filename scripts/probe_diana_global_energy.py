"""Calibrate a coupled elastic equilibrium step and apply it to two sewn native edits."""
import argparse
import json
from pathlib import Path

import ipctk
import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import spsolve

from diana_ccd import SewnStep
from drape_diana_bodice import assemble
from probe_diana_vertical_energy import energy
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, dihedral_angle_and_grad
from test_hanging_strip_grid import equilibrium, strip


def jacobian(ids, gradients, n):
    m, width = ids.shape
    cols = (3 * ids[:, :, None] + np.arange(3)).ravel()
    return coo_matrix((gradients.ravel(), (np.repeat(np.arange(m), 3*width), cols)),
                      shape=(m, 3*n)).tocsr()


def solve(mesh, pins, wrist, start, contact):
    cs = build_constraints(mesh, XPBDConfig(), pins)
    reps, weld = np.unique(cs.node, return_inverse=True)
    x = start[reps].copy()
    np.testing.assert_array_equal(x[weld], start)
    fixed = np.unique(weld[pins])
    free = np.repeat(~np.isin(np.arange(len(x)), fixed), 3)
    mass = np.bincount(weld, weights=cs.mass)
    force = (mass[:,None] * [[0,9.81,0]]).ravel()
    links = weld[np.vstack((cs.stretch_idx, cs.shear_idx))]
    hinges = weld[cs.bend_idx]
    rest = np.r_[cs.stretch_rest, cs.shear_rest]
    weights = 1/np.sqrt(np.r_[cs.stretch_alpha, cs.shear_alpha, cs.bend_alpha])
    shift = diags(np.repeat(mass,3)[free]/.05**2)
    guard = None
    if contact:
        guard = SewnStep(mesh, "local")
        guard.initialize(cs, cs.x0)
        assert not guard.intersections(x)
    history = []
    stop = "iteration_cap"
    for i in range(51):
        v = x[links[:,1]] - x[links[:,0]]
        length = np.linalg.norm(v, axis=1)
        axis = v/length[:,None]
        angle, grad = dihedral_angle_and_grad(x, hinges)
        j = vstack([jacobian(links, np.stack([-axis,axis],axis=1), len(x)),
                    jacobian(hinges, grad, len(x))]).tocsr()
        j = (diags(weights) @ j)[:,free]
        residual = weights * np.r_[length-rest, angle-cs.bend_rest]
        gradient = j.T @ residual + force[free]
        val = float(energy(x[weld], cs).sum())
        profile = np.maximum(x[fixed,1].min()-x[:,1],0)
        profile /= profile[weld[wrist]].mean()
        direction = np.zeros_like(x)
        direction[:,1] = profile
        vertical_N = float(gradient @ direction.ravel()[free])
        if i == 0:
            eps = 1e-7
            deriv = (energy((x+eps*direction)[weld],cs).sum() -
                     energy((x-eps*direction)[weld],cs).sum())/(2*eps)
            np.testing.assert_allclose(vertical_N, deriv, rtol=1e-5, atol=1e-6)
        item = dict(i=i, energy_J=val, cuff_y_mm=1000*x[weld[wrist],1].mean(),
                    residual_N=float(np.linalg.norm(gradient)), vertical_N=vertical_N)
        history.append(item)
        if i == 50:
            break
        step = np.zeros_like(x)
        step.ravel()[free] = spsolve((j.T @ j + shift).tocsc(), -gradient)
        if np.max(np.linalg.norm(step,axis=1)) < 1e-9:
            stop = "small_unconstrained_step"
            break
        step *= min(1., .005/np.max(np.linalg.norm(step,axis=1)))
        if guard:
            step = guard.resolve_normals(x, step)
            step *= min(1., .005/max(np.max(np.linalg.norm(step,axis=1)),1e-25))
        np.testing.assert_allclose(step[fixed], 0, atol=1e-12)
        alpha = 1.
        if guard:
            alpha = ipctk.compute_collision_free_stepsize(guard.collision_mesh, x, x+step)
            if alpha < 1:
                alpha *= .9
        for _ in range(24):
            candidate = x + alpha*step
            if energy(candidate[weld], cs).sum() < val and (not guard or (
                    ipctk.is_step_collision_free(guard.collision_mesh, x, candidate)
                    and not guard.intersections(candidate))):
                x = candidate
                break
            alpha *= .5
        else:
            stop = "no_feasible_descent"
            break
    return x[weld], dict(stop=stop, history=history)


def run(root):
    calib = {}
    for spacing in (20,10):
        mesh, pins, hem = strip(spacing)
        cs = build_constraints(mesh, XPBDConfig(), pins)
        ref = -equilibrium(cs)[hem,1].mean()
        x, trace = solve(mesh, pins, hem, cs.x0, False)
        drop = 1000*(cs.x0[hem,1]-x[hem,1]).mean()
        np.testing.assert_allclose(drop, ref, atol=.001, rtol=0)
        calib[spacing] = dict(reference_mm=ref, global_mm=drop, stop=trace["stop"])
    out = root/"global-equilibrium-pilot"
    out.mkdir(exist_ok=True)
    (out/"calibration.json").write_text(json.dumps(calib))
    factory, pins, _, wrist = assemble(json.loads((root/"input.json").read_text()),1)
    for name in ("targetA", "targetB"):
        with np.load(root/"free-ccd-local"/f"{name}-101.npz") as z:
            assert json.loads(str(z["row"]))["outcome"] == "static"
            start = z["xyz"].astype(float)/1000
        x, trace = solve(factory(name), pins["free"], wrist, start, True)
        np.savez_compressed(out/f"{name}.npz", xyz=1000*x, trace=json.dumps(trace))
        print(name, trace["stop"], trace["history"][-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    ipctk.set_num_threads(2)
    run(p.parse_args().root)
