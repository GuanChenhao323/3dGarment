"""Measure the potential along a collision-checked vertical warp of a settled top."""
import argparse
import csv
import json
from pathlib import Path

import ipctk
import numpy as np

from diana_ccd import SewnStep
from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, dihedral_angle_and_grad


def energy(x, cs):
    terms = []
    for ij, rest, compliance in ((cs.stretch_idx, cs.stretch_rest, cs.stretch_alpha),
                                 (cs.shear_idx, cs.shear_rest, cs.shear_alpha)):
        strain = np.linalg.norm(x[ij[:, 1]] - x[ij[:, 0]], axis=1) - rest
        terms.append(.5 * np.sum(strain**2 / compliance))
    angle, _ = dihedral_angle_and_grad(x, cs.bend_idx)
    terms.append(.5 * np.sum((angle-cs.bend_rest)**2 / cs.bend_alpha))
    terms.append(9.81 * (cs.mass @ x[:, 1]))
    return np.array(terms)


def run(root):
    factory, pins, _, wrists = assemble(json.loads((root/"input.json").read_text()), 1)
    rows = []
    for name in ("targetA", "targetB", "decodedA", "decodedB", "geometryOnly", "source"):
        mesh = factory(name)
        cs = build_constraints(mesh, XPBDConfig(), pins["free"])
        guard = SewnStep(mesh, "local")
        guard.initialize(cs, cs.x0)
        for seed in (101, 211, 307):
            with np.load(root/"free-ccd-local"/f"{name}-{seed}.npz") as data:
                assert json.loads(str(data["row"]))["outcome"] == "static"
                x = data["xyz"].astype(float) / 1000
            start = x[guard.reps]
            np.testing.assert_array_equal(start[guard.inverse], x)
            fixed = guard.inverse[guard.fixed]
            profile = np.maximum(start[fixed, 1].min() - start[:, 1], 0)
            amplitude = profile[guard.inverse[wrists]].mean()
            assert amplitude > 0 and not np.any(profile[fixed]) and not guard.intersections(start)
            profile /= amplitude
            e = energy(x, cs)
            shift = energy(x + np.array([0, .001, 0]), cs) - e
            np.testing.assert_allclose(shift, [0, 0, 0, .001*9.81*cs.mass.sum()], atol=1e-10)
            for mm in (-1, -.01, .01, 1):
                end = start.copy()
                end[:, 1] += mm * .001 * profile
                path_clear = bool(ipctk.is_step_collision_free(guard.collision_mesh, start, end))
                pairs = guard.intersections(end)
                points = end[guard.inverse]
                np.testing.assert_allclose(1000*(points[wrists]-x[wrists])[:, :, 1].mean(), mm)
                delta = energy(points, cs) - e
                rows.append(dict(body=root.name, name=name, seed=seed, cuff_shift_mm=mm, path_clear=int(path_clear),
                                 end_pairs=pairs, stretch_J=delta[0], shear_J=delta[1], bend_J=delta[2],
                                 gravity_J=delta[3], total_J=delta.sum()))
    with (root/"vertical_energy.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    ipctk.set_num_threads(2)
    run(p.parse_args().root)
