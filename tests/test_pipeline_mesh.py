import os
import tempfile
import unittest

import numpy as np

from sewable.core import Pattern, Panel, Stitch, Line, QuadBezier, Arc
from sewable.core.synth import bodice_with_sleeves, gathered_skirt
from sewable.pipeline.body import (procedural_body, capsule_mesh, write_obj, load_obj_body, SDFGrid, _capsule_sdf,
                                   estimate_landmarks)
from sewable.pipeline.fixtures import tank_top
from sewable.pipeline.mesh import mesh_pattern, check_mesh, points_at_fractions, triangulate_loop, triangle_min_angles
from sewable.pipeline.place import initial_placement, classify_panels, place_heuristic


def sewable_bodice():
    return bodice_with_sleeves(body_w=150, shoulder_x=130, neck_x=60)


def concave_panel_pattern():
    """A panel with a deep concave notch (armhole-like scoop and an inner corner) stitched to a strip."""
    V = np.array([[0, 0], [300, 0], [300, 250], [200, 250], [200, 80], [120, 80], [100, 250], [0, 250]], float)
    n = len(V)
    edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
    edges[5] = QuadBezier(V[5], np.array([150.0, 200.0]), V[6])            # bulges into the notch
    p = Panel("odd", V, [(i, (i + 1) % n) for i in range(n)], edges)
    S = np.array([[0, 0], [250, 0], [250, 40], [0, 40]], float)
    strip = Panel("strip", S, [(i, (i + 1) % 4) for i in range(4)], [Line(S[i], S[(i + 1) % 4]) for i in range(4)])
    st = [Stitch(("odd", 2), ("strip", 0), flip=True), Stitch(("odd", 7), ("strip", 2), flip=False)]
    return Pattern("concave", {"odd": p, "strip": strip}, st)


class MeshTest(unittest.TestCase):
    def test_synth_garments_valid(self):
        for p in (sewable_bodice(), gathered_skirt(), tank_top(), concave_panel_pattern()):
            for h in (12.0, 30.0):
                m = mesh_pattern(p, h, use_triangle=False)
                self.assertEqual(check_mesh(m, p), [], f"{p.name} h={h}")
                self.assertGreater(m.quality["min_angle_deg"], 15.0, f"{p.name} h={h}")
                self.assertLessEqual(m.quality["max_edge_mm"], 2.2 * h)
                self.assertEqual(len(m.seam_pairs), len(p.stitches))

    def test_seam_correspondence_counts_and_flip(self):
        p = sewable_bodice()
        m = mesh_pattern(p, 15.0)
        for k, s in enumerate(p.stitches):
            pairs = m.seam_pairs[k]
            va, vb = m.edge_vertices[tuple(s.a)], m.edge_vertices[tuple(s.b)]
            self.assertEqual(len(va), len(vb))
            self.assertEqual(len(pairs), len(va))
            # endpoints: flip=False pairs start-start, flip=True pairs a.start with b.end
            ea, eb = p.edge(s.a), p.edge(s.b)
            np.testing.assert_allclose(m.rest_2d[pairs[0, 0]], ea.start, atol=1e-6)
            np.testing.assert_allclose(m.rest_2d[pairs[0, 1]], eb.end if s.flip else eb.start, atol=1e-6)
            # same arc-length fractions on both sides
            fa = [m.boundary[int(v)][2] if int(v) in m.boundary and m.boundary[int(v)][1] == s.a[1] else None
                  for v in pairs[1:-1, 0]]
            fb = [m.boundary[int(v)][2] for v in pairs[1:-1, 1]]
            fb = [1 - f for f in fb] if s.flip else fb
            np.testing.assert_allclose(fa, fb, atol=1e-9)

    def test_gather_seam_has_proportional_spacing(self):
        p = gathered_skirt()
        m = mesh_pattern(p, 20.0)
        pr = m.seam_pairs[0]
        la = np.linalg.norm(np.diff(m.rest_2d[pr[:, 0]], axis=0), axis=1)
        lb = np.linalg.norm(np.diff(m.rest_2d[pr[:, 1]], axis=0), axis=1)
        self.assertAlmostEqual(la.sum() / lb.sum(), 1.5, places=3)

    def test_points_at_fractions_arc_length(self):
        for e in (QuadBezier(np.array([0., 0]), np.array([50., 80]), np.array([100., 0])),
                  Arc(np.array([0., 0]), np.array([100., 0]), 70.0, False, "left")):
            P = points_at_fractions(e, np.linspace(0, 1, 11))
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            self.assertLess(seg.max() - seg.min(), 0.02 * seg.mean())
            self.assertAlmostEqual(seg.sum(), e.length(), delta=0.01 * e.length())

    def test_triangle_backend_if_available(self):
        try:
            import triangle  # noqa: F401
        except ImportError:
            self.skipTest("triangle not installed")
        p = sewable_bodice()
        m = mesh_pattern(p, 15.0, use_triangle=True)
        self.assertEqual(check_mesh(m, p), [])

    def test_fallback_cdt_on_comb(self):
        # comb-shaped polygon: many reflex vertices, boundary edges not in the plain Delaunay triangulation
        top = [(x, 100.0 if i % 2 == 0 else 20.0) for i, x in enumerate(np.linspace(300, 0, 13))]
        loop = np.array([(0.0, 0.0), (300.0, 0.0)] + top[:-1] + [(0.0, 100.0)])
        P, T, method = triangulate_loop(loop, 15.0, use_triangle=False)
        self.assertEqual(method, "scipy-cdt")
        a = P[T]
        area = 0.5 * ((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0]))
        self.assertTrue((area > 0).all())
        poly_area = 0.5 * float(np.dot(loop[:, 0], np.roll(loop[:, 1], -1)) - np.dot(loop[:, 1], np.roll(loop[:, 0], -1)))
        self.assertAlmostEqual(area.sum(), poly_area, delta=1e-6 * poly_area)


class BodyTest(unittest.TestCase):
    def test_obj_mesh_sdf_matches_capsule(self):
        a, b, r = np.array([0, 0, 0.]), np.array([0, 300, 50.]), 100.0
        V, F = capsule_mesh(a, b, r, 32, 8)
        f = os.path.join(tempfile.mkdtemp(), "cap.obj")
        write_obj(f, V, F)
        body = load_obj_body(f, units="mm", grid_res_mm=12.0)
        g = body.ensure_grid()
        n = g.values.shape
        axes = [g.origin[k] + g.h * np.arange(n[k]) for k in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        d_true, _ = _capsule_sdf(G, a, b, r)
        self.assertLess(np.abs(g.values.ravel() - d_true).max(), 1.5)      # polygonal approximation of the capsule
        rng = np.random.default_rng(0)
        P = rng.uniform(V.min(0) - 40, V.max(0) + 40, (3000, 3))
        dt, gt = _capsule_sdf(P, a, b, r)
        far = np.abs(dt) > 15
        self.assertTrue(((body.sdf(P) < 0) == (dt < 0))[far].all())
        cos = (body.sdf_grad(P) * gt).sum(1)
        self.assertGreater(np.median(cos[far]), 0.99)

    def test_obj_units_and_landmarks(self):
        body = procedural_body()
        V, F = body.display_mesh()
        f = os.path.join(tempfile.mkdtemp(), "proc_cm.obj")
        write_obj(f, V / 10.0, F)                               # written in cm like GCD bodies
        b2 = load_obj_body(f)
        self.assertEqual(b2.meta["units"], "cm(auto)")
        np.testing.assert_allclose(b2.vertices.max(0), V.max(0), atol=0.01)
        lm = estimate_landmarks(b2.vertices)
        self.assertAlmostEqual(lm["torso"]["half_width"], 185.0, delta=45.0)
        self.assertIn("left", lm["arms"])
        self.assertGreater(lm["arms"]["left"]["wrist"][0], lm["arms"]["left"]["shoulder"][0])

    def test_procedural_sdf(self):
        body = procedural_body()
        self.assertLess(body.sdf([[0, 1200, 0]])[0], -60)           # torso centre (capsules at x=+-60, r=125)
        self.assertGreater(body.sdf([[0, 1200, 400]])[0], 200)       # in front of the body
        g = body.sdf_grad([[0, 1200, 300]])[0]
        self.assertGreater(g[2], 0.97)
        grid = body.ensure_grid(20.0)
        P = np.array([[0, 1200, 300.0], [300, 1000, 0], [0, 1500, 0]])
        np.testing.assert_allclose(grid.sample(P), body.sdf(P), atol=8.0)   # min-of-capsules is non-smooth inside


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.body = procedural_body()

    def _check(self, p, mode, h=30.0):
        m = mesh_pattern(p, h)
        out = initial_placement(m, self.body, p, mode=mode)
        self.assertEqual(out.meta["placement"]["inside_after"], 0)
        self.assertGreaterEqual(self.body.sdf(out.x).min(), 0.0)
        self.assertEqual(out.x.shape, (m.n_vertices, 3))
        # placement is isometric for every panel: 2D edge lengths preserved in 3D before push-out
        return out

    def test_metadata_and_heuristic(self):
        for p in (sewable_bodice(), tank_top()):
            self._check(p, "metadata")
            self._check(p, "heuristic")
        self._check(gathered_skirt(), "heuristic")

    def test_heuristic_wrap_is_isometric_and_classifies(self):
        p = tank_top()
        info = classify_panels(p)
        self.assertEqual((info["front"]["group"], info["back"]["group"]), ("front", "back"))
        m = mesh_pattern(p, 30.0)
        X, _ = place_heuristic(m, p, self.body)                 # raw wrap, before the SDF push-out
        E = m.edges()
        L2 = np.linalg.norm(m.rest_2d[E[:, 0]] - m.rest_2d[E[:, 1]], axis=1)
        L3 = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
        self.assertLess(np.abs(L3 / L2 - 1).max(), 0.01)
        out = initial_placement(m, self.body, p, mode="heuristic")
        # front faces +z, back -z
        self.assertGreater(out.x[out.panel_vertex_ids("front"), 2].mean(), 100)
        self.assertLess(out.x[out.panel_vertex_ids("back"), 2].mean(), -100)

    def test_sleeve_side_from_adjacency(self):
        info = classify_panels(sewable_bodice())
        self.assertEqual(info["sleeve"]["role"], "sleeve")
        self.assertEqual(info["sleeve"]["side"], "left")    # stitched to the front's +x armhole


if __name__ == "__main__":
    unittest.main()
