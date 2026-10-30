import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sewable.eval import stats as S
from sewable.eval.fixtures import synthetic_sim_diagnostics

TABLE = [[20, 5], [10, 15]]  # rows a = 0/1, cols b = 0/1


def _pairs_from_table(T):
    a, b = [], []
    for i in range(2):
        for j in range(2):
            a += [bool(i)] * T[i][j]
            b += [bool(j)] * T[i][j]
    return a, b


class AgreementTest(unittest.TestCase):
    def test_kappa_pabak_hand_values(self):
        # po = 35/50 = 0.7; pe = 0.5*0.6 + 0.5*0.4 = 0.5 -> kappa = 0.4; PABAK = 2*0.7 - 1 = 0.4
        self.assertAlmostEqual(S.kappa(TABLE), 0.4)
        self.assertAlmostEqual(S.pabak(TABLE), 0.4)
        a, b = _pairs_from_table(TABLE)
        self.assertAlmostEqual(S.kappa(a, b), 0.4)
        # asymmetric prevalence: [[45, 3], [2, 0]] -> po = 0.9, pe = 0.96*0.94 + 0.04*0.06 = 0.9048
        self.assertAlmostEqual(S.kappa([[45, 3], [2, 0]]), (0.9 - 0.9048) / (1 - 0.9048))
        self.assertAlmostEqual(S.pabak([[45, 3], [2, 0]]), 0.8)

    def test_kappa_perfect_and_undefined(self):
        self.assertEqual(S.kappa([1, 0, 1], [1, 0, 1]), 1.0)
        self.assertTrue(math.isnan(S.kappa([1, 1, 1], [1, 1, 1])))

    def test_fleiss(self):
        self.assertAlmostEqual(S.fleiss_kappa([[3, 0], [0, 3], [3, 0]]), 1.0)
        # Fleiss (1971)-style small example computed by hand: items with counts [2,1],[1,2],[3,0],[0,3]
        # P_i = (4+1-3)/6 = 1/3, 1/3, 1, 1 -> Pbar = 2/3; p = (6/12, 6/12) -> Pe = 0.5 -> kappa = 1/3
        self.assertAlmostEqual(S.fleiss_kappa([[2, 1], [1, 2], [3, 0], [0, 3]]), 1 / 3)
        self.assertAlmostEqual(S.fleiss_kappa([["y", "y", "n"], ["n", "n", "y"], ["y", "y", "y"], ["n", "n", "n"]], counts=False), 1 / 3)


class McNemarTest(unittest.TestCase):
    def test_hand_values(self):
        r = S.mcnemar(TABLE)  # n01 = 5, n10 = 10
        self.assertEqual((r["n01"], r["n10"]), (5, 10))
        p_exact = 2 * sum(math.comb(15, k) for k in range(6)) / 2 ** 15        # 0.30176
        self.assertAlmostEqual(r["p_exact"], p_exact)
        self.assertAlmostEqual(r["p_midp"], p_exact - math.comb(15, 5) / 2 ** 15)  # 0.21011
        self.assertAlmostEqual(r["chi2"], 25 / 15)
        self.assertAlmostEqual(r["chi2_cc"], 16 / 15)
        self.assertAlmostEqual(r["p_a"], 25 / 50)
        self.assertAlmostEqual(r["p_b"], 20 / 50)
        self.assertAlmostEqual(r["diff"], 0.1)

    def test_arrays_and_counts_agree(self):
        a, b = _pairs_from_table(TABLE)
        r1, r2 = S.mcnemar(a, b), S.mcnemar(None, n01=5, n10=10)
        self.assertAlmostEqual(r1["p_exact"], r2["p_exact"])
        self.assertEqual(S.mcnemar([[3, 0], [0, 4]])["p_exact"], 1.0)

    def test_power_and_sample_size(self):
        n = S.mcnemar_sample_size(0.15, 0.03)
        self.assertGreaterEqual(S.mcnemar_power(n, 0.15, 0.03), 0.8)
        self.assertLess(S.mcnemar_power(max(n // 3, 2), 0.15, 0.03), 0.8)
        self.assertGreater(S.mcnemar_power(2000, 0.15, 0.03), 0.999)


class IntervalTest(unittest.TestCase):
    def test_wilson(self):
        lo, hi = S.wilson_ci(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)
        self.assertEqual(S.wilson_ci(0, 10)[0], 0.0)

    def test_bootstrap(self):
        b = S.bootstrap_ci(np.full(30, 2.0))
        self.assertEqual((b["lo"], b["hi"], b["estimate"]), (2.0, 2.0, 2.0))
        x = np.random.default_rng(0).normal(10, 1, 400)
        b = S.bootstrap_ci(x, n_boot=500)
        self.assertLess(b["lo"], 10.0)
        self.assertGreater(b["hi"], 10.0)
        d = S.bootstrap_ci((x, x - 1), lambda u, v: float(np.mean(u - v)), n_boot=200)
        self.assertAlmostEqual(d["lo"], 1.0)
        c = S.bootstrap_ci(np.arange(10.0), clusters=[0] * 5 + [1] * 5, n_boot=200)
        self.assertLessEqual(c["lo"], c["estimate"])


class ThresholdSweepTest(unittest.TestCase):
    def setUp(self):
        self.diag = synthetic_sim_diagnostics(120, n_frames=300, seed=1)

    def _ssr(self, **kw):
        base = {"motion_mm": 0.3, "static_frac": 0.015, "frame_cap": 300, "max_body_collisions": None, "max_self_collisions": None}
        base.update(kw)
        return S.threshold_sweep(self.diag, [base])["rows"][0]["ssr"]

    def test_monotone_in_each_threshold(self):
        seq = [self._ssr(motion_mm=m) for m in (0.1, 0.2, 0.3, 0.6, 1.0, 3.0)]
        self.assertEqual(seq, sorted(seq))
        self.assertLess(seq[0], seq[-1])
        seq = [self._ssr(frame_cap=f) for f in (20, 50, 100, 200, 300)]
        self.assertEqual(seq, sorted(seq))
        self.assertLess(seq[0], seq[-1])
        seq = [self._ssr(static_frac=s) for s in (0.002, 0.005, 0.015, 0.05)]
        self.assertEqual(seq, sorted(seq))
        seq = [self._ssr(max_self_collisions=c) for c in (0, 1, 3, 10)]
        self.assertEqual(seq, sorted(seq))
        self.assertLessEqual(seq[-1], self._ssr())

    def test_grid_and_named(self):
        r = S.threshold_sweep(self.diag, {"motion_mm": [0.1, 1.0], "frame_cap": [100, 300]})
        self.assertEqual(len(r["rows"]), 4)
        named = S.threshold_sweep(self.diag, S.SSR_DEFINITIONS)
        names = {row["name"] for row in named["rows"]}
        self.assertEqual(names, set(S.SSR_DEFINITIONS))
        crashed = sum(d["crashed"] for d in self.diag)
        comp = next(row for row in named["rows"] if row["name"] == "particles_completes")
        self.assertEqual(comp["n_success"], len(self.diag) - crashed)

    def test_not_evaluable(self):
        r = S.ssr_success({"id": "x", "crashed": False, "n_frames": 10}, motion_mm=0.3, static_frac=0.01)
        self.assertIsNone(r)
        self.assertFalse(S.ssr_success({"crashed": True}))


class ReliabilityTest(unittest.TestCase):
    def test_test_retest(self):
        M = [[True, True, True], [False, False, False], [True, True, True], [False, False, None]]
        r = S.test_retest(M)
        self.assertEqual(r["fleiss_kappa"], 1.0)
        self.assertEqual(r["unanimous_frac"], 1.0)
        self.assertEqual(r["pairs"]["0-1"]["kappa"], 1.0)
        self.assertEqual(r["pairs"]["0-2"]["n"], 3)

    def test_cross_simulator_matrix(self):
        out = {"A": [True, False, True, True, None], "B": [True, False, False, True, True], "C": [True, False, True, True, False]}
        m = S.cross_simulator_matrix(out)
        self.assertEqual(m["kappa"]["A"]["A"], 1.0)
        self.assertEqual(m["n"]["A"]["B"], 4)
        self.assertAlmostEqual(m["agreement"]["A"]["B"], 0.75)
        self.assertIn("A|B", m["pairs"])

    def test_association(self):
        sim = [True] * 6 + [False] * 4
        spr = [True, True, True, False, False, False, False, False, True, False]
        a = S.association(sim, spr, score=[0.1, 0.2, 0.3, 4, 5, 6, 7, 8, 0.5, 9])
        self.assertEqual(a["sim_success_but_spr_fail"], 3)
        self.assertEqual(a["sim_fail_but_spr_pass"], 1)
        self.assertEqual(a["table"], [[3.0, 1.0], [3.0, 3.0]])
        self.assertIn("spearman_rho", a)

    def test_logit_irls_recovers(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=4000)
        y = (rng.random(4000) < 1 / (1 + np.exp(-(-0.5 + 1.0 * x)))).astype(float)
        f = S.logit_irls(np.column_stack([np.ones_like(x), x]), y, ["c", "x"])
        self.assertTrue(f["converged"])
        self.assertAlmostEqual(f["coef"][0], -0.5, delta=0.15)
        self.assertAlmostEqual(f["coef"][1], 1.0, delta=0.15)


class PreregTest(unittest.TestCase):
    def test_write_prereg(self):
        with tempfile.TemporaryDirectory() as d:
            p = S.write_prereg({"date": "2026-11-13", "versions": {"SOLVER_VERSION": 1}}, Path(d) / "sub" / "prereg.md")
            t = p.read_text()
        for needle in ("Hypotheses", "exact McNemar", "n = 2000", "α = 0.05", "Exclusion rules", "T2 pass", "SOLVER_VERSION",
                       "Registered: 2026-11-13", "power"):
            self.assertIn(needle, t)


if __name__ == "__main__":
    unittest.main()
