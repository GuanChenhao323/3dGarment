"""Filter the linear trajectory between consecutive sewn, free-armhole XPBD states."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from igl.copyleft.cgal import remesh_self_intersections
import ipctk
import numpy as np

from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, closed_seam_groups, settle_frame
from sewable.pipeline.xpbd_warp import simulate_warp


class SewnStep:
    def __init__(self, mesh, mode, common_start=None):
        self.mesh = mesh
        self.mode = mode
        self.steps = []
        self.common_start = common_start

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
        self.edges = np.asfortranarray(edges, dtype=np.int32)
        self.triangles = np.asfortranarray(self.faces, dtype=np.int32)
        self.mobility = 1 / np.bincount(self.inverse, weights=cs.mass)
        self.mobility[self.inverse[self.fixed]] = 0
        if self.intersections(self.last):
            raise ValueError("CCD requires a clean input")
        source = self.common_start if self.common_start is not None else cs
        np.testing.assert_array_equal(cs.node, source.node)
        ids, offsets, weights = closed_seam_groups(source)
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

    def resolve_normals(self, start, displacement):
        contacts = ipctk.NormalCollisions()
        contacts.build(self.collision_mesh, start, .002)
        nodes, gradients, margins = [], [], []
        for group in (contacts.vv_collisions, contacts.ev_collisions, contacts.ee_collisions, contacts.fv_collisions):
            for stencil in group:
                ids = np.asarray(stencil.vertex_ids(self.edges, self.triangles))
                active = ids >= 0
                xyz = start[ids[active]].ravel()
                distance = np.sqrt(stencil.compute_distance(xyz))
                if distance <= 1e-14:
                    continue
                grad = np.zeros((4, 3))
                grad[active] = stencil.compute_distance_gradient(xyz).reshape(-1, 3) / (2 * distance)
                nodes.append(np.maximum(ids, 0))
                gradients.append(grad)
                margins.append(.0002 - distance)
        if not nodes:
            return displacement
        ids = np.asarray(nodes)
        grad = np.asarray(gradients)
        weighted = self.mobility[ids, None] * grad
        denom = np.einsum("ijk,ijk->i", grad, weighted)
        movable = denom > 1e-12
        result = displacement.copy()
        for _ in range(8):
            deficit = margins - np.einsum("ijk,ijk->i", grad, result[ids])
            active = movable & (deficit > 1e-8)
            if not np.any(active):
                break
            rows = ids[active]
            weights = weighted[active]
            impulses = (deficit[active] / denom[active])[:, None, None] * weights
            delta = np.zeros_like(result)
            np.add.at(delta, rows, impulses)
            count = np.bincount(rows.ravel(), weights=np.any(weights != 0, axis=2).ravel(), minlength=len(start))
            result += delta / np.maximum(count, 1)[:, None]
        return result

    def accept(self, positions, initial=False):
        proposed = positions[self.reps].copy()
        proposed[self.inverse[self.fixed]] = self.pin_pos
        start, end = self.last.astype(float), proposed.astype(float)
        displacement = end - start
        alpha = 1.
        request = float(1000 * np.linalg.norm(displacement, axis=1).max())
        if not initial and self.mode == "local":
            displacement = self.resolve_normals(start, displacement)
            end = start + displacement
        if initial or self.mode != "control":
            alpha = ipctk.compute_collision_free_stepsize(self.collision_mesh, start, end)
            if alpha < 1.:
                alpha *= .9
            proposed = (start + alpha * displacement).astype(np.float32)
            # Rounding to the solver's working precision can consume a small clearance.
            while not np.array_equal(proposed, self.last) and not ipctk.is_step_collision_free(
                    self.collision_mesh, start, proposed.astype(float)):
                alpha *= .5
                proposed = (start + alpha * displacement).astype(np.float32)
        motion = float(1000 * np.linalg.norm(proposed.astype(float) - start, axis=1).max())
        if initial:
            self.jitter_alpha = alpha
        else:
            self.steps.append((alpha, request, motion))
        self.last = proposed
        return np.ascontiguousarray(proposed[self.inverse])


def run(root, local, paired_seed=None, grid=None):
    ipctk.set_num_threads(2)
    raw = (root / "input.json").read_bytes()
    factory, pins, cap, wrist = assemble(json.loads(raw), grid or 1)
    seed = paired_seed if paired_seed is not None else 101
    cfg = XPBDConfig(backend="warp", fabric="cotton", seed=seed, jitter_mm=1., damping=6.,
                     frame_cap=600, time_cap_s=240, static_consecutive=12, iterations=1, closed_seams=True)
    if grid is not None:
        local = True
        cfg.jitter_mm = 0.
        cfg.time_cap_s = 900
        cfg.stop_at_static = False
    source = None
    names = ("targetA", "targetB")
    if paired_seed is not None:
        local = True
        cfg.stop_at_static = False
        names = ("targetA", "targetB", "decodedA", "decodedB", "geometryOnly", "source")
        source = build_constraints(factory("source"), cfg, pins["free"])
        outdir = root / "free-ccd-local"
        outdir.mkdir(exist_ok=True)
        protocol = dict(fine=1, input=sha256(raw).hexdigest(), contact="ipc-1.6.1",
                        script=sha256(Path(__file__).read_bytes()).hexdigest())
        protocol_path = outdir / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise RuntimeError("existing results use a different protocol")
        protocol_path.write_text(json.dumps(protocol))
    rows = []
    for name in names:
        for mode in (("local",) if local else ("control", "global")):
            if paired_seed is not None:
                path = outdir / f"{name}-{seed}.npz"
                if path.exists():
                    continue
            mesh = factory(name)
            guard = SewnStep(mesh, mode, source)
            outcome = None
            primary = None
            primary_frame = None
            consecutive = 0
            def observe(frame, x, info):
                nonlocal outcome, primary, primary_frame, consecutive
                if guard.intersections(guard.last):
                    outcome = "intersection"
                recent = guard.steps[-30:]
                if outcome is None and len(recent) == 30 and all(
                        requested > .1 and moved < .001 for _, requested, moved in recent):
                    outcome = "blocked"
                if (paired_seed is not None or grid is not None) and frame >= settle_frame(cfg):
                    consecutive = consecutive + 1 if info["moving_fraction"] < cfg.static_fraction else 0
                    if consecutive == cfg.static_consecutive and primary is None:
                        primary, primary_frame = x.copy(), frame
                    if outcome is None and primary_frame is not None and frame == primary_frame + 60:
                        outcome = "static"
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
            if paired_seed is not None:
                x = primary if primary is not None else sim.final
                row["registered_static_frame"] = primary_frame
                row["extra_frames"] = sim.frames_simulated - 1 - primary_frame if primary_frame is not None else 0
                row["extra_cuff_drift_mm"] = float((sim.final[wrist] - x[wrist])[:, :, 1].mean())
                np.testing.assert_allclose(x[pins["free"]], mesh.x[pins["free"]], rtol=0, atol=.001)
                with NamedTemporaryFile(dir=outdir, delete=False) as f:
                    tmp = Path(f.name)
                    try:
                        np.savez_compressed(f, xyz=x, cuff=x[wrist].mean(axis=1), cap=x[cap].mean(axis=1),
                                            late_cuff=sim.final[wrist].mean(axis=1), late_xyz=sim.final,
                                            frames=sim.frames_simulated, settled=row["outcome"] == "static",
                                            gaps=sim.seam_alignment_max_mm, crossings=sim.penetration["self_intersecting_edges"],
                                            start=sha256(guard.initial.tobytes()).hexdigest(), row=json.dumps(row))
                    except BaseException:
                        tmp.unlink(missing_ok=True)
                        raise
                tmp.replace(path)
            elif grid is not None:
                path = root / f"ccd_grid{grid}_{name}.npz"
                x = primary if primary is not None else sim.final
                row["registered_static_frame"] = primary_frame
                row["primary_cuff_y"] = float(x[wrist][:,:,1].mean())
                row["late_cuff_y"] = float(sim.final[wrist][:,:,1].mean())
                row["faces"] = len(mesh.faces)
                with path.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(f,xyz=x,late_xyz=sim.final,row=json.dumps(row))
                path.with_suffix(".partial").replace(path)
            else:
                filename = "ccd_local.json" if local else "ccd_global.json"
                (root / filename).write_text(json.dumps(rows, indent=2))
            print(root.name, row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--local", action="store_true")
    protocol = p.add_mutually_exclusive_group()
    protocol.add_argument("--paired-seed", type=int, choices=[101, 211, 307])
    protocol.add_argument("--grid", type=int, choices=[1,2])
    args = p.parse_args()
    run(args.root, args.local, args.paired_seed, args.grid)
