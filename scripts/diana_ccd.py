"""Filter the linear trajectory between consecutive sewn, free-armhole XPBD states."""
import argparse
import json
from pathlib import Path

from igl.copyleft.cgal import remesh_self_intersections
import ipctk
import numpy as np

from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, closed_seam_groups
from sewable.pipeline.xpbd_warp import simulate_warp


class SewnStep:
    def __init__(self, mesh, mode):
        self.mesh = mesh
        self.mode = mode
        self.steps = []

    def initialize(self, cs, jittered):
        reps, self.inverse = np.unique(cs.node, return_inverse=True)
        self.reps = reps
        self.fixed = np.flatnonzero(cs.inv_mass == 0)
        self.pin_pos = cs.x0[self.fixed].astype(np.float32)
        self.faces = self.inverse[self.mesh.faces].astype(np.int64)
        edges = np.unique(np.sort(self.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        self.last = cs.x0[reps].astype(np.float32)
        np.testing.assert_allclose(self.last[self.inverse], cs.x0, atol=1e-7, rtol=0)
        self.collision_mesh = ipctk.CollisionMesh(self.last.astype(float), edges, self.faces)
        if self.intersections(self.last):
            raise ValueError("CCD requires a clean input")
        ids, offsets, weights = closed_seam_groups(cs)
        jittered = jittered.copy()
        jittered[ids] = np.repeat(np.add.reduceat(jittered[ids] * weights[:, None], offsets[:-1], axis=0),
                                  np.diff(offsets), axis=0)
        # Both arms start from the same certified jitter perturbation.
        result = self.accept(jittered.astype(np.float32), initial=True)
        self.initial = result.copy()
        if self.intersections(self.last):
            raise ValueError("projected perturbation intersects")
        return result

    def intersections(self, welded):
        return len(remesh_self_intersections(welded.astype(float), self.faces, detect_only=True)[2])

    def accept(self, positions, initial=False):
        proposed = positions[self.reps].copy()
        proposed[self.inverse[self.fixed]] = self.pin_pos
        start, end = self.last.astype(float), proposed.astype(float)
        displacement = end - start
        alpha = 1.
        if initial or self.mode == "global":
            alpha = ipctk.compute_collision_free_stepsize(self.collision_mesh, start, end)
            if alpha < 1.:
                alpha *= .9
            proposed = (start + alpha * displacement).astype(np.float32)
            # Rounding to the solver's working precision can consume a small clearance.
            while not np.array_equal(proposed, self.last) and not ipctk.is_step_collision_free(
                    self.collision_mesh, start, proposed.astype(float)):
                alpha *= .5
                proposed = (start + alpha * displacement).astype(np.float32)
        request = float(1000 * np.linalg.norm(displacement, axis=1).max())
        motion = float(1000 * np.linalg.norm(proposed.astype(float) - start, axis=1).max())
        if initial:
            self.jitter_alpha = alpha
        else:
            self.steps.append((alpha, request, motion))
        self.last = proposed
        return np.ascontiguousarray(proposed[self.inverse])


def run(root):
    ipctk.set_num_threads(2)
    factory, pins, _, wrist = assemble(json.loads((root / "input.json").read_text()), 1)
    rows = []
    for name in ("targetA", "targetB"):
        for mode in ("control", "global"):
            mesh = factory(name)
            cfg = XPBDConfig(backend="warp", fabric="cotton", seed=101, jitter_mm=1., damping=6.,
                             frame_cap=600, time_cap_s=240, static_consecutive=12, iterations=1, closed_seams=True)
            guard = SewnStep(mesh, mode)
            outcome = None
            def observe(frame, x, info):
                nonlocal outcome
                if guard.intersections(guard.last):
                    outcome = "intersection"
                recent = guard.steps[-30:]
                if outcome is None and len(recent) == 30 and all(
                        requested > .1 and moved < .001 for _, requested, moved in recent):
                    outcome = "blocked"
                return outcome is not None

            sim = simulate_warp(mesh, None, cfg, pinned=pins["free"], callback=observe, step_filter=guard)
            steps = np.asarray(guard.steps)
            pairs = guard.intersections(guard.last)
            cuff_dy = float((sim.final[wrist][:, :, 1] - 1000 * guard.initial[wrist][:, :, 1]).mean())
            row = dict(target=name, mode=mode, outcome=outcome or sim.meta["stopped_by"],
                       frames=sim.frames_simulated, final_pairs=pairs, cuff_dy_mm=cuff_dy,
                       jitter_alpha=guard.jitter_alpha, substeps=len(steps), clipped=int(np.sum(steps[:, 0] < 1)),
                       last_request_mm=float(steps[-1, 1]), last_accepted_mm=float(steps[-1, 2]),
                       max_seam_mm=max(sim.seam_alignment_max_mm), runtime_s=sim.runtime_s)
            rows.append(row)
            (root / "ccd_global.json").write_text(json.dumps(rows, indent=2))
            print(root.name, row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
