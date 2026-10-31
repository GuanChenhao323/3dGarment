"""D-024: census and SewCheck T2 grade every declared seam relation by its residual in mm (pass <= 1, warn <= 3,
fail > 3); ratios are informational."""
import unittest

from sewable.check import CheckConfig, check_pattern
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
        # declared r 2 mm (in gathered length) away from the geometry: warn, although |ratio - r| is what it is
        self.c.args["r"] = (self.la - 2.0) / self.lb
        row = self._row(self.g)
        self.assertAlmostEqual(row["residual_mm"], relation_residual(self.s, self.c), places=9)
        self.assertEqual(row["status"], "warn")
        self.c.args["r"] = (self.la - 5.0) / self.lb
        self.assertEqual(self._row(self.g)["status"], "fail")
        self.c.args["r"] = self.la / self.lb
        self.assertEqual(self._row(self.g)["status"], "pass")

    def test_t2_gather_policy(self):
        self.c.args["r"] = (self.la - 2.0) / self.lb
        mm = check_pattern(self.s, self.g).by_check("gather_ratio")[0]
        self.assertEqual((mm.status, mm.unit), ("warn", "mm"))
        self.assertIn("ratio_diff", mm.ids)
        old = check_pattern(self.s, self.g, CheckConfig(gather_policy="ratio")).by_check("gather_ratio")[0]
        self.assertEqual(old.unit, "ratio")


if __name__ == "__main__":
    unittest.main()
