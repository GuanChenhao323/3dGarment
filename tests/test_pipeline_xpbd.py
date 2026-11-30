import ast
import os
import time
import unittest

import numpy as np

from sewable.pipeline.body import procedural_body
from sewable.pipeline.fixtures import tank_top, square_sheet
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import initial_placement, place_metadata
from sewable.pipeline.xpbd import (XPBDConfig, simulate, dihedral_angle_and_grad, hash_pairs, build_constraints,
                                   self_collision_project, count_self_intersections, sew_alpha_at, warp_available)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class KernelTest(unittest.TestCase):
    def test_closed_seam_junction_mass_and_anchor(self):
        from types import SimpleNamespace
        from sewable.pipeline.xpbd import closed_seam_groups
        cs=SimpleNamespace(sew_idx=np.array([[0,1],[1,2],[3,4]]),node=np.array([2,2,2,4,4]),
                           x0=np.zeros((5,3)),inv_mass=np.array([1.,.5,.25,0.,1.]),mass=np.array([1,2,4,3,1]))
        ids,offsets,weights=closed_seam_groups(cs)
        np.testing.assert_array_equal(ids,np.arange(5))
        np.testing.assert_array_equal(offsets,[0,3,5])
        np.testing.assert_allclose(weights,[1/7,2/7,4/7,1,0])
        cs.x0[2,1]=.01
        with self.assertRaises(ValueError):
            closed_seam_groups(cs)

    def test_dihedral_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(3)
        Q = np.array([[0, 1, 2, 3]])
        for _ in range(4):
            x = rng.normal(size=(4, 3))
            th, G = dihedral_angle_and_grad(x, Q)
            fd = np.zeros((4, 3))
            for i in range(4):
                for k in range(3):
                    xp, xm = x.copy(), x.copy()
                    xp[i, k] += 1e-6
                    xm[i, k] -= 1e-6
                    fd[i, k] = (dihedral_angle_and_grad(xp, Q)[0][0] - dihedral_angle_and_grad(xm, Q)[0][0]) / 2e-6
            np.testing.assert_allclose(G[0], fd, atol=1e-6)
        flat = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0]], float)
        self.assertAlmostEqual(dihedral_angle_and_grad(flat, Q)[0][0], 0.0)

    def test_spatial_hash_matches_brute_force(self):
        rng = np.random.default_rng(0)
        Q, D = rng.uniform(0, 100, (400, 3)), rng.uniform(0, 100, (300, 3))
        q, d = hash_pairs(Q, D, 9.0)
        dist = np.linalg.norm(Q[:, None] - D[None], axis=2)
        ref = set(zip(*np.nonzero(dist <= 9.0)))
        self.assertEqual(set(zip(q.tolist(), d.tolist())), {(int(a), int(b)) for a, b in ref})
        self.assertEqual(len(q), len(ref))

    def test_vertex_triangle_projection_restores_side(self):
        # one free vertex crossing a pinned triangle during a substep is projected back to its start side
        from sewable.pipeline.mesh import GarmentMesh
        rest = np.array([[0, 0], [100, 0], [0, 100], [20, 20], [21, 20], [20, 21]], float)
        F = np.array([[0, 1, 2], [3, 4, 5]])
        m = GarmentMesh(["a", "b"], rest, np.array([0, 0, 0, 1, 1, 1]), F, np.array([0, 1]), {}, {}, [], [])
        x_start = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [20, 20, 2], [21, 20, 2], [20, 21, 2]], float) * 1e-3
        cfg = XPBDConfig()
        cs = build_constraints(m, cfg, pinned=[0, 1, 2], x0_mm=x_start * 1e3)
        x = x_start.copy()
        x[3:, 2] = -1e-3                         # moved through the plane z = 0
        x2, acc, cnt, n = self_collision_project(x, x_start, cs.inv_mass, cs, 3e-3)
        x2 = x2 + acc / np.maximum(cnt, 1)[:, None]
        self.assertGreater(n, 0)
        self.assertTrue((x2[3:, 2] >= 3e-3 - 1e-9).all())
        np.testing.assert_allclose(x2[:3], x_start[:3])          # pinned triangle unchanged
        self.assertEqual(count_self_intersections(x_start * 1e3, F, np.arange(6)), 0)

    def test_sewing_ramp_is_monotone(self):
        cfg = XPBDConfig()
        a = [sew_alpha_at(f, cfg) for f in range(cfg.sew_ramp_frames + 5)]
        self.assertTrue(all(a[i] >= a[i + 1] for i in range(len(a) - 1)))
        self.assertAlmostEqual(a[0], cfg.sew_compliance_start)
        self.assertAlmostEqual(a[-1], cfg.sew_compliance)

    def test_config_yaml_and_presets(self):
        path = os.path.join(ROOT, "configs", "xpbd_default.yaml")
        for fab in ("cotton", "denim", "silk"):
            cfg = XPBDConfig.from_yaml(path, fabric=fab, frame_cap=123)
            self.assertEqual(cfg.fabric, fab)
            self.assertEqual(cfg.frame_cap, 123)
            self.assertEqual(cfg.static_fraction, 0.015)
            self.assertEqual(cfg.static_move_mm, 0.3)
        self.assertGreater(XPBDConfig.from_yaml(path, fabric="denim").density_kg_m2,
                           XPBDConfig.from_yaml(path, fabric="silk").density_kg_m2)
        self.assertEqual(XPBDConfig.from_dict(XPBDConfig(fabric="silk").to_dict()), XPBDConfig(fabric="silk"))


class DrapeTest(unittest.TestCase):
    """Numpy reference on a tiny two-panel garment (~700 vertices) around the procedural body."""

    @classmethod
    def setUpClass(cls):
        cls.body = procedural_body()
        cls.pattern = tank_top()
        mesh = mesh_pattern(cls.pattern, 35.0)
        cls.mesh = initial_placement(mesh, cls.body, cls.pattern, mode="heuristic")
        cls.cfg = XPBDConfig(backend="numpy", record_every=10)
        t = time.time()
        cls.sim = simulate(cls.mesh, cls.body, cls.cfg)
        cls.wall = time.time() - t

    def test_seams_close(self):
        sim = self.sim
        self.assertGreater(sim.history["seam_mean_mm"][0], 20.0)          # seams start open
        self.assertLess(max(sim.seam_alignment_mm), 2.0)
        self.assertLess(max(sim.seam_alignment_max_mm), 2.0)

    def test_static_within_cap(self):
        self.assertIsNotNone(self.sim.static_frame)
        self.assertLess(self.sim.static_frame, self.cfg.frame_cap)
        self.assertEqual(self.sim.meta["stopped_by"], "static")
        self.assertLess(self.sim.history["moving_fraction"][-1], self.cfg.static_fraction)

    def test_no_body_penetration_beyond_margin(self):
        pen = self.sim.penetration
        self.assertEqual(pen["body_vertices_beyond_margin"], 0)
        self.assertEqual(pen["body_vertices_inside"], 0)
        self.assertGreaterEqual(self.body.sdf(self.sim.final).min(), -self.cfg.collision_margin_mm)
        self.assertEqual(pen["self_intersecting_edges"], 0)

    def test_garment_hangs_on_shoulders(self):
        x = self.sim.final
        lm = self.body.landmarks
        self.assertGreater(x[:, 1].max(), lm["shoulder_y"] - 30)      # did not slide off
        self.assertLess(self.sim.strain["front"]["p95"], 0.1)

    def test_result_bookkeeping(self):
        sim = self.sim
        self.assertEqual(sim.frames[-1], sim.frames_simulated - 1)
        self.assertEqual(sim.positions[-1].shape, (self.mesh.n_vertices, 3))
        self.assertEqual(len(sim.seam_alignment_mm), len(self.pattern.stitches))
        self.assertEqual(sim.backend, "numpy")
        self.assertEqual(sim.config["frame_cap"], 2400)
        print(f"\n[timing] numpy XPBD tank top: {self.mesh.n_vertices} vertices, {sim.frames_simulated} frames, "
              f"{sim.runtime_s:.1f} s ({1e3 * sim.runtime_s / sim.frames_simulated:.0f} ms/frame)")


class HangingClothTest(unittest.TestCase):
    def test_square_pinned_corners_reaches_rest(self):
        p = square_sheet(400.0)
        m = mesh_pattern(p, 40.0)
        m.x = place_metadata(m, p)                                   # horizontal sheet at y = 0
        corners = [int(np.argmin(np.linalg.norm(m.rest_2d - c, axis=1))) for c in [(0, 0), (400, 0), (400, 400), (0, 400)]]
        cfg = XPBDConfig(zero_gravity_frames=0, gravity_ramp_frames=0, sew_ramp_frames=0, frame_cap=600)
        sim = simulate(m, None, cfg, pinned=corners)
        self.assertIsNotNone(sim.static_frame)
        np.testing.assert_allclose(sim.final[corners], m.x[corners], atol=1e-9)    # pins hold
        self.assertLess(sim.final[:, 1].min(), -20.0)                              # it sags
        self.assertLess(sim.strain["sheet"]["mean"], 0.05)


class WarpTest(unittest.TestCase):
    def test_warp_module_is_valid_python(self):
        with open(os.path.join(ROOT, "sewable", "pipeline", "xpbd_warp.py")) as fh:
            src = fh.read()
        tree = ast.parse(src)
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for k in ("k_integrate", "k_solve_distance", "k_solve_bend", "k_apply_deltas", "k_body_collision",
                  "k_self_vertex_triangle", "k_self_vertex_vertex", "k_update_velocity", "simulate_warp"):
            self.assertIn(k, names)

    def test_numpy_warp_parity(self):
        if not warp_available():
            self.skipTest("warp not installed")
        body = procedural_body()
        body.ensure_grid(15.0)        # bake the analytic SDF, then make both backends use the same grid
        body.analytic = None
        p = tank_top()
        mesh = initial_placement(mesh_pattern(p, 35.0), body, p, mode="heuristic")
        base = dict(frame_cap=300, record_every=50)
        a = simulate(mesh, body, XPBDConfig(backend="numpy", **base))
        b = simulate(mesh, body, XPBDConfig(backend="warp", **base))
        self.assertLess(abs(np.mean(a.seam_alignment_mm) - np.mean(b.seam_alignment_mm)), 0.5)
        self.assertLess(np.median(np.linalg.norm(a.final - b.final, axis=1)), 5.0)
        if a.static_frame and b.static_frame:
            self.assertLess(abs(a.static_frame - b.static_frame), 0.15 * a.static_frame + 5)


if __name__ == "__main__":
    unittest.main()
