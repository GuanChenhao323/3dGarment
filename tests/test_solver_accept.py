"""D-006: solver acceptance separated from the displacement budget (move_budget 'fail' | 'report')."""
import unittest

import numpy as np

from sewable.core import RESIDUAL_TOL_MM
from sewable.core.synth import inject_seam_error
from sewable.eval.fixtures import perturb_pattern
from sewable.solver import (REJECT_REASONS, SOLVER_VERSION, SolverConfig, SolveResult, accepted, displacement_stats,
                            solve)
from sewable.solver.baselines import solve_global_lsq
from sewable.solver.fixtures import bodice_case, bodice_ease_case, mirror_case, skirt_case
from sewable.solver.variables import VarIndex

SIGMAS = (0.5, 2.0, 5.0, 10.0, 20.0)
SEEDS = range(6)


def _cases():
    return [("bodice", bodice_case()), ("eased", bodice_ease_case()), ("skirt", skirt_case()),
            ("mirror", mirror_case())]


def _pts(p):
    return VarIndex(p).read_full(p)


class ConfigTest(unittest.TestCase):
    def test_defaults_and_validation(self):
        cfg = SolverConfig()
        self.assertEqual(cfg.move_budget, "fail")
        self.assertEqual(cfg.max_move_mm, 5.0)
        self.assertGreater(cfg.abort_move_mm, cfg.max_move_mm)
        self.assertEqual(cfg.replace(move_budget="report").move_budget, "report")
        self.assertEqual(cfg.to_json()["move_budget"], "fail")
        with self.assertRaises(ValueError):
            SolverConfig(move_budget="ignore")
        self.assertEqual(SOLVER_VERSION, "solver-1.1.0")
        self.assertEqual(REJECT_REASONS, {"degenerate", "unsolvable", "diverged", "max_iter", "stalled",
                                          "no_free_variables"})

    def test_accepted_helper(self):
        p, g = bodice_case()
        base = solve(p, g)
        self.assertTrue(accepted(base))
        for reason in sorted(REJECT_REASONS):
            r = SolveResult(base.pattern, True, 0, 0.0, {}, [], {}, [], reason)
            self.assertFalse(accepted(r), reason)
        self.assertFalse(accepted(SolveResult(base.pattern, False, 0, 0.0, {}, [], {}, [], "moved_too_much")))
        self.assertTrue(accepted(SolveResult(base.pattern, True, 0, 0.0, {}, [], {}, [], "converged",
                                             exceeded_move_budget=True)))

    def test_displacement_stats(self):
        p, g = bodice_case()
        r = SolveResult(p, True, 0, 0.0, {}, [], {"a": 1.0, "b": 2.0, "c": 3.0, "d": 10.0}, [])
        s = displacement_stats(r)
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["median_mm"], 2.5)
        self.assertAlmostEqual(s["p95_mm"], float(np.percentile([1, 2, 3, 10], 95)))
        self.assertEqual(s["max_mm"], 10.0)
        empty = displacement_stats(SolveResult(p, True, 0, 0.0, {}, [], {}, []))
        self.assertEqual(empty, {"median_mm": 0.0, "p95_mm": 0.0, "max_mm": 0.0, "mean_mm": 0.0, "n": 0})
        # per-slot stats: the largest slot move equals the largest per-panel move
        q = inject_seam_error(p, 0, 8.0)
        r = solve(q, g, SolverConfig(move_budget="report"))
        sv = displacement_stats(r, original=q)
        self.assertEqual(sv["n"], len(_pts(q)))
        self.assertAlmostEqual(sv["max_mm"], max(r.moved_mm.values()), places=9)
        self.assertLessEqual(sv["median_mm"], sv["p95_mm"])


class GroundTruthTest(unittest.TestCase):
    def test_sewable_gt_is_accepted_without_displacement(self):
        for name, (p, g) in _cases():
            for mode in ("fail", "report"):
                r = solve(p, g, SolverConfig(move_budget=mode))
                self.assertTrue(accepted(r), (name, mode, r.summary()))
                self.assertFalse(r.exceeded_move_budget)
                for s in (displacement_stats(r), displacement_stats(r, original=p)):
                    self.assertLess(s["p95_mm"], 1e-6, name)
                    self.assertLess(s["max_mm"], 1e-6, name)


class ReportModeTest(unittest.TestCase):
    def test_budget_reported_not_failed(self):
        p, g = bodice_case()
        q = inject_seam_error(p, 0, 10.0)
        r = solve(q, g, SolverConfig(max_move_mm=0.5, move_budget="report"))
        self.assertTrue(r.converged, r.summary())
        self.assertEqual(r.reason, "converged")
        self.assertTrue(r.exceeded_move_budget)
        self.assertTrue(r.summary()["exceeded_move_budget"])
        self.assertTrue(accepted(r))
        self.assertTrue(r.log[-1]["exceeded_move_budget"])
        self.assertLess(r.max_residual_mm, RESIDUAL_TOL_MM)

    def test_abort_move_is_divergence_guard(self):
        p, g = bodice_case()
        q = inject_seam_error(p, 0, 10.0)                     # needs ~3.7 mm
        for lf in (True, False):
            r = solve(q, g, SolverConfig(max_move_mm=0.5, abort_move_mm=3.0, move_budget="report", local_first=lf))
            self.assertFalse(r.converged)
            self.assertEqual(r.reason, "diverged")
            self.assertFalse(accepted(r))

    def test_acceptance_flat_while_displacement_rises(self):
        # D-006 verification: under 'report' the acceptance rate does not fall with sigma while displacement p95
        # rises; under 'fail' the budget drags acceptance down (the two curves separate)
        for name, (p, g) in _cases():
            acc = {"fail": [], "report": []}
            p95 = []
            for sigma in SIGMAS:
                n = {"fail": 0, "report": 0}
                d = []
                for seed in SEEDS:
                    q = perturb_pattern(p, sigma, seed)
                    for mode in ("fail", "report"):
                        r = solve(q, g, SolverConfig(move_budget=mode))
                        n[mode] += accepted(r)
                        if mode == "report":
                            d.append(displacement_stats(r, original=q)["p95_mm"])
                for mode in n:
                    acc[mode].append(n[mode] / len(SEEDS))
                p95.append(float(np.median(d)))
            self.assertTrue(all(b >= a for a, b in zip(acc["report"], acc["report"][1:])), (name, acc))
            self.assertEqual(acc["report"][-1], 1.0, (name, acc))
            self.assertTrue(all(b > a for a, b in zip(p95, p95[1:])), (name, p95))
            self.assertGreater(p95[-1], SolverConfig().max_move_mm)
            self.assertLess(acc["fail"][-1], acc["report"][-1], (name, acc))

    def test_idempotent_in_report_mode(self):
        cfg = SolverConfig(move_budget="report")
        for name, (p, g) in _cases():
            r1 = solve(perturb_pattern(p, 10.0, 1), g, cfg)
            self.assertTrue(accepted(r1), (name, r1.summary()))
            r2 = solve(r1.pattern, g, cfg)
            self.assertEqual(r2.iterations, 0)
            self.assertLess(float(np.abs(_pts(r1.pattern) - _pts(r2.pattern)).max()), 1e-6)
            self.assertTrue(accepted(r2))


class FailModeUnchangedTest(unittest.TestCase):
    def test_fail_mode_only_differs_in_reason(self):
        # same solved geometry in both modes; 'fail' rejects exactly the results over the budget
        for name, (p, g) in _cases():
            for sigma in (2.0, 10.0):
                for seed in range(3):
                    q = perturb_pattern(p, sigma, seed)
                    rf = solve(q, g, SolverConfig())
                    rr = solve(q, g, SolverConfig(move_budget="report"))
                    np.testing.assert_array_equal(_pts(rf.pattern), _pts(rr.pattern))
                    self.assertEqual(rf.exceeded_move_budget, rr.exceeded_move_budget)
                    if rf.exceeded_move_budget:
                        self.assertEqual((rf.converged, rf.reason), (False, "moved_too_much"))
                        self.assertFalse(accepted(rf))
                        self.assertTrue(accepted(rr))
                    else:
                        self.assertEqual((rf.converged, rf.reason), (rr.converged, rr.reason))

    def test_fail_mode_moved_too_much_and_flag(self):
        p, g = bodice_case()
        r = solve(inject_seam_error(p, 0, 10.0), g, SolverConfig(max_move_mm=0.5))
        self.assertEqual((r.converged, r.reason), (False, "moved_too_much"))
        self.assertTrue(r.exceeded_move_budget)
        self.assertFalse(accepted(r))

    def test_baseline_honours_move_budget(self):
        p, g = bodice_case()
        q = inject_seam_error(p, 0, 10.0)
        rf = solve_global_lsq(q, g, SolverConfig(max_move_mm=0.5))
        rr = solve_global_lsq(q, g, SolverConfig(max_move_mm=0.5, move_budget="report"))
        self.assertEqual(rf.reason, "moved_too_much")
        self.assertEqual(rr.reason, "converged")
        self.assertTrue(rr.exceeded_move_budget and accepted(rr))


if __name__ == "__main__":
    unittest.main()
