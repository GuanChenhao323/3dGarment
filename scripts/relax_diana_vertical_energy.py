"""Fit one vertical scale using material energy and verify another feasible direction."""
import argparse
import csv
import json
from pathlib import Path

import ipctk
import numpy as np
from scipy.optimize import minimize_scalar

from diana_ccd import SewnStep
from drape_diana_bodice import assemble
from probe_diana_vertical_energy import energy
from sewable.pipeline.xpbd import XPBDConfig, build_constraints


def run(root):
    factory, pins, _, wrists = assemble(json.loads((root/"input.json").read_text()), 1)
    rows = []
    for name in ("targetA", "targetB", "decodedA", "decodedB", "geometryOnly", "source"):
        mesh = factory(name)
        cs = build_constraints(mesh, XPBDConfig(), pins["free"])
        guard = SewnStep(mesh, "local")
        guard.initialize(cs, cs.x0)
        fixed = guard.inverse[guard.fixed]
        cuff = guard.inverse[wrists]

        def clear(start, end):
            return bool(ipctk.is_step_collision_free(guard.collision_mesh, start, end)
                        and not guard.intersections(end))

        def total(x):
            return float(energy(x[guard.inverse], cs).sum())

        for seed in (101, 211, 307):
            with np.load(root/"free-ccd-local"/f"{name}-{seed}.npz") as z:
                assert json.loads(str(z["row"]))["outcome"] == "static"
                start = z["xyz"][guard.reps].astype(float)/1000
            depth = np.maximum(start[fixed,1].min()-start[:,1], 0)

            def warp(scale):
                x = start.copy()
                x[:,1] += (1-scale)*depth
                return x

            grid = np.linspace(.60, 1.20, 31)
            values = [total(warp(s)) for s in grid]
            i = int(np.argmin(values))
            opt = minimize_scalar(lambda s: total(warp(s)), method="bounded",
                                  bounds=(grid[max(0,i-1)], grid[min(len(grid)-1,i+1)]),
                                  options={"xatol": 1e-8})
            if not opt.success:
                raise RuntimeError(opt.message)
            scale = float(opt.x if opt.fun < values[i] else grid[i])
            end = warp(scale)
            e = total(end)
            valid = clear(start, end)
            row = dict(body=root.name, name=name, seed=seed, scale=scale, valid=int(valid),
                       original_cuff_mm=1000*start[cuff,1].mean(), candidate_cuff_mm=1000*end[cuff,1].mean(),
                       energy_difference_J=e-total(start))
            for mm, tag in ((-1, "down"), (1, "up")):
                q = np.maximum(end[fixed,1].min()-end[:,1], 0)**2
                perturbed = end.copy()
                perturbed[:,1] += .001 * mm * q/q[cuff].mean()
                row[tag+"_valid"] = int(valid and clear(end, perturbed))
                row[tag+"_J"] = total(perturbed)-e
            rows.append(row)
    with (root/"vertical_minimum.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    ipctk.set_num_threads(2)
    run(p.parse_args().root)
