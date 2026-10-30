import unittest

import numpy as np

from sewable.compile import CompileProfile, notch_positions
from sewable.compile.compiler import is_symmetric


class ProfileTest(unittest.TestCase):
    def test_defaults(self):
        p = CompileProfile()
        p.validate()
        self.assertEqual(p.allowance_for("neckline"), 6.0)
        self.assertEqual(p.allowance_for("seam"), 10.0)
        self.assertEqual(p.allowance_for("armhole"), 10.0)
        self.assertEqual(p.allowance_for("shoulder"), 13.0)
        self.assertEqual(p.allowance_for("side"), 13.0)
        self.assertEqual(p.allowance_for("hem"), 30.0)
        self.assertEqual(p.allowance_for("fold"), 0.0)
        self.assertEqual(p.allowance_for("no_such_role"), 10.0)
        self.assertEqual(p.notch_depth_mm, 4.0)
        self.assertEqual(p.decimals, 2)
        self.assertEqual(CompileProfile(notch_shape="V").notch_width_mm, 8.0)
        self.assertEqual(p.notch_width_mm, 0.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            CompileProfile(allowance_mm={"hem": 50.0}).validate()
        with self.assertRaises(ValueError):
            CompileProfile(units="CM").validate()
        with self.assertRaises(ValueError):
            CompileProfile(corner_default="round").validate()
        with self.assertRaises(ValueError):
            CompileProfile.from_dict({"bogus": 1})

    def test_corner_rules(self):
        p = CompileProfile()
        self.assertEqual(p.corner_rule("seam", "hem"), "mirror_fold")
        self.assertEqual(p.corner_rule("fold", "hem"), "intersect")
        self.assertEqual(p.corner_rule("seam", "opening"), "mitre")
        q = CompileProfile.from_dict({"corner_rules": {"opening|seam": "square"}})
        self.assertEqual(q.corner_rule("seam", "opening"), "square")
        self.assertEqual(q.corner_rule("hem", "side"), "mirror_fold")

    def test_yaml_matches_defaults(self):
        y = CompileProfile.from_yaml("configs/compile_default.yaml")
        self.assertEqual(y.to_dict(), CompileProfile().to_dict())
        self.assertEqual(CompileProfile.from_dict(CompileProfile().to_dict()).to_dict(), CompileProfile().to_dict())


class NotchRuleTest(unittest.TestCase):
    def test_positions(self):
        p = CompileProfile()
        self.assertEqual(notch_positions(40.0, p), [])
        for L in np.linspace(60, 3000, 300):
            pos = notch_positions(float(L), p)
            self.assertTrue(pos)
            self.assertFalse(is_symmetric(pos, L, p.notch_sym_tol_mm), L)
            self.assertLessEqual(pos[0], p.notch_first_mm + 1e-9)
            gaps = np.diff([0.0] + pos + [L])
            self.assertLessEqual(gaps[1:].max(), p.notch_max_spacing_mm + 1e-6)
            self.assertTrue(all(0 < s < L for s in pos))
        long = notch_positions(1400.0, p)
        self.assertAlmostEqual(long[0], 250.0)
        self.assertEqual(len(long), 2)  # 250, 825 (tail 575)


if __name__ == "__main__":
    unittest.main()
