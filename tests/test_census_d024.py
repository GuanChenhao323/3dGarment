"""D-024 / D-025: census and SewCheck T2 grade every declared seam relation by its residual on the seam line in mm
(pass <= 1, warn <= 3, fail > 3); ratios are informational."""
import unittest

from sewable.check import CheckConfig, check_pattern
from sewable.check.seamline import seam_line_residual
from sewable.eval.sewability import relation_residual, seam_rows
from tests.fixtures_check_compile import clean_skirt, full_graph


class CensusMmGradingTest(unittest.TestCase):
    def setUp(self):
        self.s = clean_skirt()
        self.g = full_graph(self.s)
        self.c = self.g.by_type("gather")[0]
        self.la = self.s.edge(tuple(self.c.args["a"])).length()
        self.lb = self.s.edge(tuple(self.c.args["b"])).length()

    def _row(self, g):
        k = next(i for i, st in enumerate(self.s.stitches)
                 if {tuple(st.a), tuple(st.b)} == {tuple(self.c.args["a"]), tuple(self.c.args["b"])})
        return seam_rows(self.s, g)[k]

    def test_gather_graded_by_mm_residual(self):
        # declared r leaves 2 mm on the seam line (after gathering): warn, whatever |ratio - r| is
        self.c.args["r"] = self.la / (self.lb + 2.0)
        row = self._row(self.g)
        self.assertAlmostEqual(row["residual_mm"], relation_residual(self.s, self.c), places=9)
        self.assertEqual(row["status"], "warn")
        self.assertAlmostEqual(row["residual_mm"], 2.0, places=6)
        self.c.args["r"] = self.la / (self.lb + 5.0)
        self.assertEqual(self._row(self.g)["status"], "fail")
        self.c.args["r"] = self.la / self.lb
        self.assertEqual(self._row(self.g)["status"], "pass")

    def test_t2_gather_policy(self):
        self.c.args["r"] = self.la / (self.lb + 2.0)
        mm = check_pattern(self.s, self.g).by_check("gather_ratio")[0]
        self.assertEqual((mm.status, mm.unit), ("warn", "mm"))
        self.assertIn("ratio_diff", mm.ids)
        old = check_pattern(self.s, self.g, CheckConfig(gather_policy="ratio")).by_check("gather_ratio")[0]
        self.assertEqual(old.unit, "ratio")


class SeamLineResidualTest(unittest.TestCase):
    """D-025 verification: the three residuals in both orientations."""

    def test_gather_example(self):
        self.assertAlmostEqual(seam_line_residual("gather", 456.0, 300.0, 1.5), 4.0)   # not |456 - 450| = 6
        self.assertAlmostEqual(seam_line_residual("gather", 444.0, 300.0, 1.5), 4.0)   # gathered side too short

    def test_plain_unchanged(self):
        self.assertAlmostEqual(seam_line_residual("seam_equal", 302.0, 300.0), 2.0)
        self.assertAlmostEqual(seam_line_residual("seam_equal", 300.0, 302.0), 2.0)

    def test_ease_both_sides(self):
        self.assertAlmostEqual(seam_line_residual("ease", 309.0, 300.0, 0.03), 0.0)      # exactly r_max
        self.assertAlmostEqual(seam_line_residual("ease", 315.0, 300.0, 0.03), 315.0 / 1.03 - 300.0)
        self.assertAlmostEqual(seam_line_residual("ease", 297.0, 300.0, 0.03), 3.0)      # long side shorter
        self.assertAlmostEqual(seam_line_residual("ease", 303.0, 300.0, 0.03), 0.0)      # inside the interval


if __name__ == "__main__":
    unittest.main()
