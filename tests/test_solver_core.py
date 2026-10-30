import math
import time
import unittest

import numpy as np

from sewable.core import Constraint, ConstraintGraph, Quantity, RESIDUAL_TOL_MM, QuadBezier, Line, Panel, Pattern
from sewable.core.synth import inject_seam_error
from sewable.solver import SOLVER_VERSION, SolverConfig, SolveResult, jacobian, make_mirrored_panel, residuals, solve
from sewable.solver.engine import Problem
from sewable.solver.fixtures import (MIRROR_AXIS, bodice_case, bodice_ease_case, dart_case, mirror_case, skirt_case,
                                     tangent_case)
from sewable.solver.variables import VarIndex


def _all_points(p):
    vidx = VarIndex(p)
    return vidx.read_full(p)


def _max_diff(p, q):
    return float(np.abs(_all_points(p) - _all_points(q)).max())


def _hard_max(res, graph):
    hard = {c.id for c in graph.constraints if not (c.type == "dimension" and c.soft)}
    return max((abs(v) for k, v in res.items() if k in hard), default=0.0)


class InjectedSeamErrorTest(unittest.TestCase):
    def test_bodice_errors_2_to_10_mm_solved_below_tol_in_under_1s(self):
        p, g = bodice_case()
        for k in range(len(p.stitches)):
            for d in (2.0, -3.5, 6.0, 10.0, -10.0):
                for side in ("a", "b"):
                    q = inject_seam_error(p, k, d, side)
                    self.assertGreater(_hard_max(residuals(q, g), g), 1.0)
                    t0 = time.perf_counter()
                    r = solve(q, g)
                    dt = time.perf_counter() - t0
                    self.assertTrue(r.converged, (k, d, side, r.summary()))
                    self.assertLess(r.max_residual_mm, RESIDUAL_TOL_MM)
                    self.assertLess(_hard_max(residuals(r.pattern, g), g), RESIDUAL_TOL_MM)  # independent check
                    self.assertLess(dt, 1.0)

    def test_global_path_also_converges(self):
        p, g = bodice_case()
        q = inject_seam_error(p, 2, 7.0)
        r = solve(q, g, SolverConfig(local_first=False))
        self.assertTrue(r.converged, r.summary())
        self.assertLess(_hard_max(residuals(r.pattern, g), g), RESIDUAL_TOL_MM)

    def test_result_fields(self):
        p, g = bodice_case()
        r = solve(inject_seam_error(p, 0, 5.0), g)
        self.assertIsInstance(r, SolveResult)
        self.assertEqual(r.version, SOLVER_VERSION)
        self.assertEqual(set(r.moved_mm), set(p.panels))
        self.assertEqual(set(r.residuals), {c.id for c in g.constraints})
        self.assertEqual(r.unsolvable, [])
        self.assertGreater(r.iterations, 0)
        self.assertTrue(any(e.get("event") == "setup" for e in r.log))

    def test_input_not_modified(self):
        p, g = bodice_case()
        q = inject_seam_error(p, 1, 5.0)
        before = _all_points(q)
        solve(q, g)
        np.testing.assert_array_equal(before, _all_points(q))


class SeamTypeTest(unittest.TestCase):
    def test_gather_ratio_honoured(self):
        p, g = skirt_case()
        for d in (3.0, -8.0):
            q = inject_seam_error(p, 0, d, "a")
            r = solve(q, g)
            self.assertTrue(r.converged, r.summary())
            La, Lb = r.pattern.edge(("skirt_f", 2)).length(), r.pattern.edge(("band_f", 0)).length()
            self.assertLess(abs(La - 1.5 * Lb), RESIDUAL_TOL_MM)
            self.assertLess(abs(Lb - 350.0), RESIDUAL_TOL_MM)       # hard waistband dimension kept

    def test_ease_inactive_when_satisfied(self):
        p, g = bodice_ease_case()
        r0 = solve(p, g)
        self.assertEqual(r0.iterations, 0)
        q = inject_seam_error(p, 0, 2.0)   # side seam: armhole shortens, ease ratio 1.015 -> 1.022 stays inside
        r = solve(q, g)
        self.assertTrue(r.converged)
        g_no_ease = ConstraintGraph([c for c in g.constraints if c.type != "ease"], dict(g.quantities), dict(g.meta))
        r2 = solve(q, g_no_ease)
        self.assertLess(_max_diff(r.pattern, r2.pattern), 1e-9)     # inactive inequalities change nothing
        for c in g.by_type("ease"):
            ratio = r.pattern.edge(c.args["a"]).length() / r.pattern.edge(c.args["b"]).length()
            self.assertTrue(1.0 + 1e-3 < ratio < 1.03 - 1e-3, ratio)

    def test_ease_active_when_violated(self):
        p, g = bodice_ease_case()
        c = g.by_type("ease")[0]             # a = sleeve cap (long side), b = front armhole
        # cap too long: ratio > 1 + r_max  -> projected onto the upper bound
        q = inject_seam_error(p, 2, 12.0, "b")
        self.assertGreater(residuals(q, g)[c.id], 1.0)
        r = solve(q, g)
        self.assertTrue(r.converged, r.summary())
        La, Lb = r.pattern.edge(c.args["a"]).length(), r.pattern.edge(c.args["b"]).length()
        self.assertLess(La - 1.03 * Lb, RESIDUAL_TOL_MM)
        self.assertLess(abs(La - 1.03 * Lb), 0.01)
        # armhole longer than the cap: ratio < 1 -> projected onto the lower bound
        q = inject_seam_error(p, 2, 12.0, "a")
        self.assertLess(residuals(q, g)[c.id], -1.0)
        r = solve(q, g)
        self.assertTrue(r.converged, r.summary())
        La, Lb = r.pattern.edge(c.args["a"]).length(), r.pattern.edge(c.args["b"]).length()
        self.assertLess(abs(La - Lb), 0.01)

    def test_dart_legs_equalised(self):
        p, g = dart_case(perturb=5.0)
        self.assertGreater(abs(residuals(p, g)["h:0"]), 3.0)
        r = solve(p, g)
        self.assertTrue(r.converged)
        pan = r.pattern.panels["skirt_b"]
        self.assertLess(abs(pan.edges[3].length() - pan.edges[4].length()), RESIDUAL_TOL_MM)
        np.testing.assert_allclose(pan.edges[3].end, pan.edges[4].start)   # shared apex

    def test_dart_apex_coincidence_rows_when_legs_do_not_share_the_vertex(self):
        p, g = dart_case(perturb=0.0)
        c = g.constraints[0]
        c.args["apex"] = ("skirt_b", 3)       # declared apex is the waist end of leg1 -> coincidence rows for leg2
        prob = Problem(p, g, SolverConfig())
        labels = [r.label for r in prob.rows()]
        self.assertIn("apex0x", labels)
        self.assertIn("apex0y", labels)

    def test_tangent_produces_smooth_join(self):
        p, g = tangent_case(kink_deg=4.0)

        def angle(pat):
            pan = pat.panels["yoke"]
            a, b = np.asarray(pan.edges[2].deriv(1.0)), np.asarray(pan.edges[3].deriv(0.0))
            return math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))

        self.assertAlmostEqual(abs(angle(p)), 4.0, places=6)
        r = solve(p, g)
        self.assertTrue(r.converged, r.summary())
        self.assertLess(abs(angle(r.pattern)), 0.06)
        self.assertIsInstance(r.pattern.panels["yoke"].edges[2], QuadBezier)   # edge types preserved
        self.assertIsInstance(r.pattern.panels["yoke"].edges[0], Line)


class MirrorTest(unittest.TestCase):
    def _assert_exact_reflection(self, pat):
        ref = make_mirrored_panel(pat.panels["front"], MIRROR_AXIS, "ref")
        fr = pat.panels["front_r"]
        np.testing.assert_allclose(fr.vertices, ref.vertices, atol=1e-9)
        for e1, e2 in zip(fr.edges, ref.edges):
            self.assertEqual(e1.kind, e2.kind)
            for a, b in zip(e1.pts, e2.pts):
                np.testing.assert_allclose(a, b, atol=1e-9)

    def test_mirror_elimination_keeps_exact_reflection(self):
        p, g = mirror_case()
        for k, d in ((0, 4.0), (2, -6.0), (4, 3.0)):
            q = inject_seam_error(p, k, d)
            r = solve(q, g, SolverConfig(max_move_mm=10.0))
            self.assertTrue(r.converged, r.summary())
            self._assert_exact_reflection(r.pattern)
            self.assertLess(r.residuals["h:5"], 1e-9)
            self.assertTrue(r.log[0]["mirrors"]["h:5"]["eliminated"])

    def test_constraint_on_mirror_panel_drives_master(self):
        p, g = mirror_case()
        c = Constraint("dimension", {"quantity": "front_r_hem", "value": 256.0}, "configured")
        c.id = "k:0"
        g.add(c)
        r = solve(p, g, SolverConfig(max_move_mm=10.0))
        self.assertTrue(r.converged, r.summary())
        self.assertAlmostEqual(r.pattern.edge(("front", 0)).length(), 256.0, delta=RESIDUAL_TOL_MM)
        self._assert_exact_reflection(r.pattern)

    def test_mirror_rows_without_elimination(self):
        p, g = mirror_case()
        q = inject_seam_error(p, 0, 4.0)
        r = solve(q, g, SolverConfig(eliminate_mirror=False, max_move_mm=10.0))
        self.assertTrue(r.converged, r.summary())
        self.assertLess(r.residuals["h:5"], RESIDUAL_TOL_MM)

    def test_self_mirror_symmetric_panel(self):
        V = np.array([(-100, 0), (100, 0), (120, 200), (40, 260), (-40, 260), (-120, 200)], float)
        V[2] += (3.0, 2.0)                    # asymmetric defect
        n = len(V)
        edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
        edges[3] = QuadBezier(V[3], np.array([1.5, 225.0]), V[4])
        pan = Panel("front_full", V, [(i, (i + 1) % n) for i in range(n)], edges)
        p = Pattern("sym", {"front_full": pan}, [])
        g = ConstraintGraph()
        g.add(Constraint("mirror", {"panel_a": "front_full", "panel_b": "front_full",
                                    "axis": {"point": [0, 0], "dir": [0, 1]}}, "harvested"))
        self.assertGreater(residuals(p, g)["c:0"], 1.0)
        r = solve(p, g)
        out = r.pattern.panels["front_full"]
        np.testing.assert_allclose(out.vertices[2], out.vertices[5] * [-1, 1], atol=1e-9)
        np.testing.assert_allclose(out.vertices[3], out.vertices[4] * [-1, 1], atol=1e-9)
        self.assertAlmostEqual(out.edges[3].pts[1][0], 0.0, places=9)   # on-axis control point stays on the axis
        self.assertLess(r.residuals["c:0"], 1e-9)

    def test_mirror_vertex_map(self):
        p, g = mirror_case()
        m = g.by_type("mirror")[0]
        m.args["vertex_map"] = {"0": 0, "3": 3}                  # consistent with geometry (JSON-style keys)
        q = inject_seam_error(p, 0, 4.0)
        r = solve(q, g, SolverConfig(max_move_mm=10.0))
        self.assertTrue(r.converged, r.summary())
        self._assert_exact_reflection(r.pattern)
        m.args["vertex_map"] = {0: 1}                             # impossible for a reflection of this loop
        r = solve(q, g, SolverConfig(max_move_mm=10.0))
        self.assertFalse(r.converged)
        self.assertIn(m.id, r.unsolvable)

    def test_mirror_topology_mismatch_is_reported(self):
        p, g = bodice_case(dims=False)
        g.add(Constraint("mirror", {"panel_a": "front", "panel_b": "sleeve", "axis": dict(MIRROR_AXIS)}, "predicted"))
        r = solve(p, g)
        self.assertFalse(r.converged)
        self.assertIn(g.constraints[-1].id, r.unsolvable)


class ConfigTest(unittest.TestCase):
    def test_panel_weights_keep_the_bodice(self):
        p, g = bodice_case(dims=False)
        q = inject_seam_error(p, 2, 6.0)      # front armhole vs sleeve cap
        r1 = solve(q, g)
        r2 = solve(q, g, SolverConfig(panel_weights={"front": 50.0, "back": 50.0}))
        self.assertTrue(r1.converged and r2.converged)
        self.assertLess(r2.moved_mm["front"], 0.5 * r1.moved_mm["front"])
        self.assertGreater(r2.moved_mm["sleeve"], r1.moved_mm["sleeve"])

    def test_freeze_vertex_and_panel(self):
        p, g = bodice_case(dims=False)
        q = inject_seam_error(p, 0, 5.0)
        r = solve(q, g, SolverConfig(freeze=["front"]))
        self.assertTrue(r.converged, r.summary())
        self.assertEqual(r.moved_mm["front"], 0.0)
        r = solve(q, g, SolverConfig(freeze=[("back", 2)]))
        np.testing.assert_array_equal(r.pattern.panels["back"].vertices[2], q.panels["back"].vertices[2])

    def test_moved_too_much_is_reported_but_pattern_returned(self):
        p, g = bodice_case()
        q = inject_seam_error(p, 0, 10.0)
        r = solve(q, g, SolverConfig(max_move_mm=0.5))
        self.assertFalse(r.converged)
        self.assertEqual(r.reason, "moved_too_much")
        self.assertLess(r.max_residual_mm, RESIDUAL_TOL_MM)
        self.assertLess(_hard_max(residuals(r.pattern, g), g), RESIDUAL_TOL_MM)

    def test_soft_dimension_yields_to_hard(self):
        p, g = bodice_case()
        c = Constraint("dimension", {"quantity": "front_hem", "value": 256.0}, "configured", soft=True)
        c.id = "k:0"
        g.add(c)
        r = solve(p, g)
        self.assertTrue(r.converged)
        self.assertLess(abs(r.residuals["h:5"]), RESIDUAL_TOL_MM)    # hard 250 kept
        self.assertAlmostEqual(r.residuals["k:0"], -6.0, delta=0.01)
        # a compatible soft dimension is met exactly
        p, g = bodice_case(dims=False)
        g.quantities["sleeve_len"] = Quantity("sleeve_len", "edge_length", [("sleeve", 1)])
        c = Constraint("dimension", {"quantity": "sleeve_len", "value": p.edge(("sleeve", 1)).length() + 3.0},
                       "configured", soft=True)
        g.add(c)
        r = solve(p, g)
        self.assertLess(abs(r.residuals[c.id]), 1e-3)


class SoftConvergenceTest(unittest.TestCase):
    def test_large_soft_change_driven_through_capped_steps(self):
        # hard rows are already satisfied; only a soft dimension (+15 mm) is unmet. With a 2 mm step cap the solver
        # must keep iterating on the soft term (not stop when the hard rows are zero after the first step).
        p, g = bodice_case(dims=False)
        g.quantities["fh"] = Quantity("fh", "edge_length", [("front", 0)])
        c = Constraint("dimension", {"quantity": "fh", "value": p.edge(("front", 0)).length() + 15.0}, "harvested",
                       soft=True)
        g.add(c)
        for lf in (True, False):
            r = solve(p, g, SolverConfig(max_move_mm=20.0, local_first=lf))
            self.assertTrue(r.converged, r.summary())
            self.assertLess(r.max_soft_residual_mm, 1e-3)
            self.assertLess(abs(r.residuals[c.id]), 1e-3)
            self.assertLess(r.max_residual_mm, RESIDUAL_TOL_MM)
            self.assertGreaterEqual(r.iterations, 7)          # 15 mm at <= 2 mm per point per step

    def test_unmet_soft_reported_honestly(self):
        p, g = bodice_case()
        c = Constraint("dimension", {"quantity": "front_hem", "value": 256.0}, "configured", soft=True)
        g.add(c)
        r = solve(p, g)
        self.assertTrue(r.converged)                          # hard relations hold
        self.assertAlmostEqual(r.max_soft_residual_mm, 6.0, delta=0.01)


class IdempotenceTest(unittest.TestCase):
    def test_solve_of_solve_changes_nothing(self):
        cases = [(bodice_case(), [(0, 5.0), (3, -8.0)]), (bodice_ease_case(), [(2, 9.0)]), (skirt_case(), [(0, 6.0)]),
                 (mirror_case(), [(1, 3.0)])]
        for (p, g), errs in cases:
            for k, d in errs:
                r1 = solve(inject_seam_error(p, k, d), g, SolverConfig(max_move_mm=20.0))
                r2 = solve(r1.pattern, g, SolverConfig(max_move_mm=20.0))
                self.assertLess(_max_diff(r1.pattern, r2.pattern), 1e-6)
                self.assertEqual(r2.iterations, 0)
        for p, g in (dart_case(), tangent_case()):
            r1 = solve(p, g)
            r2 = solve(r1.pattern, g)
            self.assertLess(_max_diff(r1.pattern, r2.pattern), 1e-6)

    def test_idempotent_with_conflicting_soft_constraint(self):
        p, g = bodice_case()
        c = Constraint("dimension", {"quantity": "front_hem", "value": 256.0}, "configured", soft=True)
        g.add(c)
        r1 = solve(p, g)
        r2 = solve(r1.pattern, g)
        self.assertLess(_max_diff(r1.pattern, r2.pattern), 1e-6)


class UnsolvableTest(unittest.TestCase):
    def test_seam_equal_and_gather_on_same_pair_reported(self):
        p, g = skirt_case()
        c = Constraint("seam_equal", {"a": ("skirt_f", 2), "b": ("band_f", 0)}, "predicted")
        c.id = "p:0"
        g.add(c)
        self.assertTrue(g.validate_against(p))          # schema check flags it too
        r = solve(p, g)
        self.assertFalse(r.converged)
        self.assertEqual(r.reason, "unsolvable")
        self.assertEqual(set(r.unsolvable), {"h:0", "p:0"})
        self.assertGreater(r.max_residual_mm, 10.0)     # not silently 'solved'
        # the returned pattern still satisfies everything outside the unsolvable subset
        self.assertLess(abs(r.residuals["h:1"]), RESIDUAL_TOL_MM)
        self.assertIn("rank", r.diagnostics)

    def test_contradiction_inside_a_garment_isolated(self):
        p, g = bodice_case()
        c = Constraint("gather", {"a": ("front", 1), "b": ("back", 1), "r": 1.2}, "predicted")
        c.id = "p:0"
        g.add(c)
        r = solve(p, g)
        self.assertFalse(r.converged)
        self.assertEqual(set(r.unsolvable), {"h:0", "p:0"})   # side seam declared plain AND gathered

    def test_contradiction_on_short_edges_not_solved_by_collapsing_them(self):
        # 40 mm edges: seam_equal + gather could be "met" by shrinking both edges to zero within the abort budget
        def rect(name, w, h):
            V = np.array([(0, 0), (w, 0), (w, h), (0, h)], float)
            return Panel(name, V, [(i, (i + 1) % 4) for i in range(4)], [Line(V[i], V[(i + 1) % 4]) for i in range(4)])
        from sewable.core import Stitch
        p = Pattern("small", {"a": rect("a", 60, 40), "b": rect("b", 30, 40)}, [Stitch(("a", 2), ("b", 0))])
        g = ConstraintGraph()
        g.add(Constraint("gather", {"a": ("a", 2), "b": ("b", 0), "r": 2.0}, "harvested"))
        g.add(Constraint("seam_equal", {"a": ("a", 2), "b": ("b", 0)}, "predicted"))
        r = solve(p, g)
        self.assertFalse(r.converged)
        self.assertEqual(set(r.unsolvable), {"c:0", "c:1"})
        self.assertGreater(r.pattern.edge(("a", 2)).length(), 10.0)

    def test_fully_frozen_constraint_reported(self):
        p, g = bodice_case(dims=False)
        q = inject_seam_error(p, 1, 3.0)
        r = solve(q, g, SolverConfig(freeze=["front", "back"]))
        self.assertFalse(r.converged)
        self.assertEqual(r.unsolvable, ["h:1"])


class JacobianTest(unittest.TestCase):
    def _fd_check(self, p, g, cfg=None):
        cfg = cfg or SolverConfig()
        J, vidx = jacobian(p, g, cfg)
        prob = Problem(p, g, cfg)
        x0 = prob.x.copy()
        self.assertEqual(J.shape, (len(vidx.rows), vidx.n_free))
        h = 1e-5
        Jfd = np.zeros_like(J)
        for j in range(vidx.n_free):
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h
            xm[j] -= h
            prob.set_x(xp)
            fp = np.array([r.value for r in prob.rows()])
            prob.set_x(xm)
            fm = np.array([r.value for r in prob.rows()])
            Jfd[:, j] = (fp - fm) / (2 * h)
        np.testing.assert_allclose(J, Jfd, atol=2e-5 * max(1.0, np.abs(J).max()))

    def test_analytic_jacobian_matches_finite_differences(self):
        self._fd_check(*bodice_ease_case())
        self._fd_check(*mirror_case())
        self._fd_check(*tangent_case())
        self._fd_check(*dart_case())
        p, g = skirt_case()   # arc hem
        g.quantities["hem"] = Quantity("hem", "edge_length", [("skirt_f", 0)])
        g.add(Constraint("dimension", {"quantity": "hem", "value": 900.0}, "configured"))
        g.quantities["w"] = Quantity("w", "panel_width", ["skirt_f", 0, 1])
        g.add(Constraint("dimension", {"quantity": "w", "value": 640.0}, "configured", soft=True))
        g.quantities["vd"] = Quantity("vd", "vertex_distance", [("skirt_f", 0), ("skirt_f", 2)])
        g.add(Constraint("dimension", {"quantity": "vd", "value": 600.0}, "configured"))
        self._fd_check(p, g)
        p, g = mirror_case()
        self._fd_check(p, g, SolverConfig(eliminate_mirror=False))

    def test_residual_signs(self):
        p, g = skirt_case()
        q = inject_seam_error(p, 0, 5.0, "a")
        self.assertAlmostEqual(residuals(q, g)["h:0"], 5.0, places=6)


if __name__ == "__main__":
    unittest.main()
