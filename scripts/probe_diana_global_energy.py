"""Calibrate a coupled elastic equilibrium step and apply it to two sewn native edits."""
import argparse
import json
from pathlib import Path

import ipctk
import numpy as np
from scipy.sparse import coo_matrix, diags, eye, triu, vstack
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


def contact_step(guard, x, hessian, gradient, free, inexact=False):
    import osqp
    contacts = ipctk.NormalCollisions()
    contacts.build(guard.collision_mesh, x, .002)
    ids, normals, limits = [], [], []
    for group in (contacts.vv_collisions, contacts.ev_collisions, contacts.ee_collisions, contacts.fv_collisions):
        for stencil in group:
            nodes = np.asarray(stencil.vertex_ids(guard.edges, guard.triangles))
            active = nodes >= 0
            xyz = x[nodes[active]].ravel()
            distance = np.sqrt(stencil.compute_distance(xyz))
            if distance <= 1e-14:
                continue
            g = np.zeros((4,3))
            g[active] = stencil.compute_distance_gradient(xyz).reshape(-1,3)/(2*distance)
            ids.append(np.maximum(nodes, 0))
            normals.append(g)
            limits.append(min(0., .2-1000*distance))
    count = len(gradient)
    mat = eye(count, format="csc")
    if ids:
        mat = vstack([jacobian(np.array(ids), np.array(normals), len(x))[:,free], mat], format="csc")
    lower = np.r_[limits, np.full(count, -5.)]
    upper = np.r_[np.full(len(limits), np.inf), np.full(count, 5.)]
    model = osqp.OSQP()
    model.setup(P=triu(hessian*1e-6, format="csc"), q=.001*gradient, A=mat, l=lower, u=upper,
                eps_abs=1e-5, eps_rel=1e-5, max_iter=800 if inexact else 4000, time_limit=30, verbose=False)
    solution = model.solve(raise_error=False)
    meta = dict(qp_status=solution.info.status, qp_iterations=solution.info.iter, contacts=len(ids))
    if solution.x is None or not np.all(np.isfinite(solution.x)):
        return None, meta
    projected = mat @ solution.x
    violation = float(max(np.max(lower-projected), np.max(projected-upper), 0))
    meta["violation_mm"] = violation
    if inexact:
        if solution.info.status_val not in (1,2,7,8) or gradient @ solution.x >= 0:
            return None, meta
        # Zero is feasible. Convexity bounds the violation after scaling by t*v.
        fraction = min(1., .0001/max(violation, 1e-25))
        trial = fraction*solution.x
        actual = mat @ trial
        if max(np.max(lower-actual), np.max(actual-upper)) > .000100001:
            raise RuntimeError("rescaled trial violates the linear acceptance tolerance")
        meta["fraction"] = fraction
        return .001*trial, meta
    if solution.info.status_val not in (1,2) or violation > .0001:
        return None, meta
    return .001*solution.x, meta


def solve(mesh, pins, wrist, start, contact, use_qp=False, inexact=False):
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
        hessian = (j.T @ j + shift).tocsc()
        if use_qp:
            direction, meta = contact_step(guard, x, hessian, gradient, free, inexact)
            item.update(meta)
            if i % 10 == 0:
                print("step", i, "energy", val, "QP", meta["qp_status"], flush=True)
            if direction is None:
                stop = "qp_incomplete"
                break
            step.ravel()[free] = direction
        else:
            step.ravel()[free] = spsolve(hessian, -gradient)
        if np.max(np.linalg.norm(step,axis=1)) < 1e-9:
            stop = "small_unconstrained_step"
            break
        step *= min(1., .005/np.max(np.linalg.norm(step,axis=1)))
        if guard and not use_qp:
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


def run(root, use_qp=False, inexact=False, seed=101):
    calib = {}
    for spacing in (20,10):
        mesh, pins, hem = strip(spacing)
        cs = build_constraints(mesh, XPBDConfig(), pins)
        ref = -equilibrium(cs)[hem,1].mean()
        x, trace = solve(mesh, pins, hem, cs.x0, False)
        drop = 1000*(cs.x0[hem,1]-x[hem,1]).mean()
        np.testing.assert_allclose(drop, ref, atol=.001, rtol=0)
        calib[spacing] = dict(reference_mm=ref, global_mm=drop, stop=trace["stop"])
    base = root if seed == 101 else root/f"global-equilibrium-seed{seed}"
    base.mkdir(exist_ok=True)
    pilot = base/"global-equilibrium-pilot"
    out = base/"global-equilibrium-qp" if use_qp else pilot
    if inexact:
        out = base/"global-equilibrium-inexact"
    out.mkdir(exist_ok=True)
    (out/"calibration.json").write_text(json.dumps(calib))
    factory, pins, _, wrist = assemble(json.loads((root/"input.json").read_text()),1)
    for name in ("targetA", "targetB"):
        path = pilot/f"{name}.npz" if use_qp else root/"free-ccd-local"/f"{name}-{seed}.npz"
        with np.load(path) as z:
            if use_qp:
                allowed = ("no_feasible_descent",) if seed == 101 else (
                    "no_feasible_descent","iteration_cap","small_unconstrained_step")
                assert json.loads(str(z["trace"]))["stop"] in allowed
            else:
                assert json.loads(str(z["row"]))["outcome"] == "static"
            start = z["xyz"].astype(float)/1000
        x, trace = solve(factory(name), pins["free"], wrist, start, True, use_qp, inexact)
        np.savez_compressed(out/f"{name}.npz", xyz=1000*x, trace=json.dumps(trace))
        print(name, trace["stop"], trace["history"][-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=(101,211,307), default=101)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--contact-qp", action="store_true")
    mode.add_argument("--inexact-qp", action="store_true")
    ipctk.set_num_threads(2)
    args = p.parse_args()
    run(args.root, args.contact_qp or args.inexact_qp, args.inexact_qp, args.seed)
