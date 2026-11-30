"""Relax the sewn paper metric near an observed drape with a fixed fidelity length."""
import argparse
import json
from pathlib import Path

import ipctk
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized

from audit_diana_bodice_strain import measures
from diana_ccd import SewnStep
from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def gradient_operator(rest, faces, weld, n):
    edges = rest[faces[:,1:]] - rest[faces[:,:1]]
    area = .5 * np.abs(np.linalg.det(edges))
    inv = np.linalg.inv(edges.transpose(0,2,1))
    g = np.concatenate([-inv.sum(axis=1,keepdims=True), inv],axis=1).transpose(0,2,1)
    rows = np.repeat(np.arange(len(faces)*2),3)
    cols = np.broadcast_to(weld[faces][:,None,:], g.shape).ravel()
    op = coo_matrix((g.ravel(), (rows,cols)), shape=(len(faces)*2,n)).tocsr()
    return op, area


def rotations(op, x):
    gradients = (op @ x).reshape(-1,2,3)
    u,s,vh = np.linalg.svd(gradients,full_matrices=False)
    return (u @ vh).reshape(-1,3), np.sum((s-1)**2,axis=1)


def probe(root, name, seed=101):
    factory,pins,_,wrists = assemble(json.loads((root/"input.json").read_text()),1)
    mesh = factory(name)
    cs = build_constraints(mesh,XPBDConfig(),pins["free"])
    guard = SewnStep(mesh,"local")
    guard.initialize(cs,cs.x0)
    with np.load(root/"free-ccd-local"/f"{name}-{seed}.npz") as record:
        if json.loads(str(record["row"]))["outcome"] != "static":
            raise ValueError("a clean, fully audited seed is required")
        start = (record["xyz"] / 1000).astype(np.float32)
    np.testing.assert_array_equal(start,start[cs.node])
    guard.last = start[guard.reps].copy()
    if guard.intersections(guard.last):
        raise ValueError("invalid input surface")
    ref = guard.last.astype(float)
    op,area = gradient_operator(mesh.rest_2d/1000,mesh.faces,guard.inverse,len(ref))
    weights = np.repeat(area,2)
    mass_area = np.bincount(guard.inverse[mesh.faces].ravel(), weights=np.repeat(area/3,3))
    fidelity = mass_area / .03**2
    fixed = np.unique(guard.inverse[guard.fixed])
    free = np.setdiff1d(np.arange(len(ref)),fixed)
    h = (op.T @ diags(weights) @ op + diags(fidelity)).tocsc()
    solve = factorized(h[free][:,free].tocsc())
    rhs_const = fidelity[:,None] * ref
    fixed_term = h[free][:,fixed] @ ref[fixed]

    def energy(x):
        _, e = rotations(op,x)
        return float(area @ e + fidelity @ np.sum((x-ref)**2,axis=1))

    def row(i):
        points = guard.last[guard.inverse].astype(float)*1000
        return dict(iteration=i,energy=energy(guard.last),pairs=guard.intersections(guard.last),
                    cuff_height_mm=float(points[wrists][:,:,1].mean()),regions=list(measures(mesh,points)))

    history = [row(0)]
    stop = "iteration_cap"
    for i in range(1,51):
        previous = guard.last.copy()
        r,_ = rotations(op,previous)
        bulk = op.T @ (weights[:,None]*r) + rhs_const
        proposal = ref.copy()
        proposal[free] = solve(bulk[free]-fixed_term)
        guard.accept(proposal[guard.inverse].astype(np.float32))
        candidate = row(i)
        if candidate["pairs"]:
            raise ValueError("contact guard produced an intersecting mesh")
        if candidate["energy"] >= history[-1]["energy"]:
            guard.last = previous
            stop = "no_descent"
            break
        history.append(candidate)
        if np.max(np.linalg.norm(guard.last-previous,axis=1)) < 1e-6:
            stop = "small_step"
            break
    return dict(design=name,seed=seed,fidelity_length_mm=30,stop=stop,history=history)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--all-available",action="store_true")
    args = p.parse_args()
    ipctk.set_num_threads(2)
    if args.all_available:
        cache = args.root/"free-ccd-metric"
        cache.mkdir(exist_ok=True)
        for src in sorted((args.root/"free-ccd-local").glob("*.npz")):
            dst = cache/(src.stem+".json")
            if dst.exists():
                continue
            name,seed = src.stem.rsplit("-",1)
            with np.load(src) as record:
                outcome = json.loads(str(record["row"]))["outcome"]
            if outcome == "static":
                full = probe(args.root,name,int(seed))
                history = full.pop("history")
                full.update(first=history[0],last=history[-1])
            else:
                full = dict(design=name,seed=int(seed),stop="input_"+outcome)
            partial = dst.with_suffix(".partial")
            try:
                partial.write_text(json.dumps(full))
                partial.replace(dst)
            finally:
                partial.unlink(missing_ok=True)
        raise SystemExit()
    result = [probe(args.root,n) for n in ("targetA","targetB")]
    (args.root/"metric_relaxation_101.json").write_text(json.dumps(result))
    for r in result:
        print(r["design"],r["stop"],[(s["iteration"],s["cuff_height_mm"],s["regions"][1]["p95_max_stretch"])
                                    for s in (r["history"][0],r["history"][-1])])
