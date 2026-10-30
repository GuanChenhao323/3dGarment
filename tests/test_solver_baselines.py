import time
import unittest

from sewable.core import RESIDUAL_TOL_MM
from sewable.core.synth import inject_seam_error
from sewable.solver import SolveResult, residuals, solve
from sewable.solver.baselines import solve_global_lsq, solve_independent_rules
from sewable.solver.benchmark import FAMILIES, make_edit_benchmark, run_benchmark
from sewable.solver.fixtures import (bodice_case, bodice_ease_case, dart_case, mirror_case, skirt_case,
                                     tangent_case)


def _cases():
    return [bodice_case(), bodice_ease_case(), skirt_case(), mirror_case()]


class BaselineTest(unittest.TestCase):
    def test_baselines_run_and_fix_simple_seam_errors(self):
        for fn in (solve_independent_rules, solve_global_lsq):
            for p, g in (bodice_case(), skirt_case()):
                q = inject_seam_error(p, 0, 4.0)
                r = fn(q, g)
                self.assertIsInstance(r, SolveResult)
                self.assertTrue(r.converged, (fn.__name__, r.summary()))
                self.assertLess(max(abs(v) for v in residuals(r.pattern, g).values()), RESIDUAL_TOL_MM)
            p, g = dart_case()
            self.assertTrue(fn(p, g).converged)

    def test_documented_case_b1_worse_on_tangent(self):
        # B1 rotates the outgoing handle about the vertex: 5.1 mm control-point move, over the 5 mm budget.
        # The minimum-norm GN step spreads the correction over both handles and the vertex: 1.9 mm.
        p, g = tangent_case(kink_deg=4.0)
        gn, b1 = solve(p, g), solve_independent_rules(p, g)
        self.assertTrue(gn.converged)
        self.assertFalse(b1.converged)
        self.assertEqual(b1.reason, "moved_too_much")
        self.assertGreater(max(b1.moved_mm.values()), 2.0 * max(gn.moved_mm.values()))

    def test_documented_case_b2_slower_on_eased_sleeve(self):
        # Armhole lengthened by 8 mm against an eased sleeve cap: the active-set GN needs 2 iterations, the
        # penalty least-squares B2 needs ~80 function evaluations (piecewise-smooth max(0, g) residuals).
        p, g = bodice_ease_case()
        q = inject_seam_error(p, 2, -8.0, "a")
        t0 = time.perf_counter(); gn = solve(q, g); t_gn = time.perf_counter() - t0
        t0 = time.perf_counter(); b2 = solve_global_lsq(q, g); t_b2 = time.perf_counter() - t0
        self.assertTrue(gn.converged and b2.converged)
        self.assertGreater(b2.iterations, 10 * gn.iterations)
        self.assertGreater(t_b2, t_gn)

    def test_b1_respects_frozen_vertices(self):
        from sewable.solver import SolverConfig
        p, g = bodice_case(dims=False)
        q = inject_seam_error(p, 0, 4.0)
        r = solve_independent_rules(q, g, SolverConfig(freeze=["front"]))
        self.assertEqual(r.moved_mm["front"], 0.0)


class BenchmarkTest(unittest.TestCase):
    def test_make_edit_benchmark(self):
        items = make_edit_benchmark(_cases(), n=50, seed=0)
        self.assertEqual(len(items), 50)
        self.assertEqual({it["family"] for it in items}, set(FAMILIES))
        self.assertEqual(items, make_edit_benchmark(_cases(), n=50, seed=0))   # deterministic
        self.assertNotEqual(items, make_edit_benchmark(_cases(), n=50, seed=1))

    def test_benchmark_end_to_end(self):
        cases = _cases()
        P, G = [p for p, _ in cases], [g for _, g in cases]
        items = make_edit_benchmark(cases, n=50, seed=0)
        gn = run_benchmark(P, G, solve, benchmark=items)
        self.assertEqual(gn["summary"]["n"], 50)
        self.assertEqual(gn["summary"]["success_rate"], 1.0, [r for r in gn["items"] if not r["success"]])
        self.assertLess(gn["summary"]["max_runtime_s"], 1.0)
        b1 = run_benchmark(P, G, solve_independent_rules, benchmark=items)
        b2 = run_benchmark(P, G, solve_global_lsq, benchmark=items)
        for out in (b1, b2):
            self.assertEqual(out["summary"]["n"], 50)
        # B1 reaches the constraints but with a much larger worst-case geometric change
        self.assertGreater(b1["summary"]["mean_max_change_mm"], 1.5 * gn["summary"]["mean_max_change_mm"])


if __name__ == "__main__":
    unittest.main()
