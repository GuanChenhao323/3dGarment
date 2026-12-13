"""Privileged replacement must preserve the predicted addresses and role."""

import unittest

from intervene_signed_ratios import plans, ratio_grid, select


class TestAddress(unittest.TestCase):
    def test_substitution(self):
        a, b, c, d = [["p", i] for i in range(4)]
        stitches = [[a, b, 0], [d, c, 1]]
        source = [["gather", 1, 1.6], 0]
        ops = [["seam_equal", c, d], ["gather", b, a, 1.31]]
        self.assertEqual(plans(stitches, source, ops), [["gather", 1, 1.31], 0])
        for rules in ([0, 0], [["gather", 0, 1.31], 0], [source[0], source[0]]):
            with self.assertRaises(ValueError):
                plans(stitches, rules, ops)
        self.assertEqual(source, [["gather", 1, 1.6], 0])

    def test_grid(self):
        self.assertEqual(ratio_grid(0), 0)
        for s in (0, 1):
            for r in (1.1, 1.31, 1.99, 3.0):
                c = ratio_grid(["gather", s, r])
                self.assertEqual(c[:2], ["gather", s])
                self.assertLessEqual(
                    abs(1 / r - 1 / c[2]), (1 / 1.1 - 1 / 3) / 256 + 1e-12
                )
                self.assertEqual(c, ratio_grid(c))

    def test_select(self):
        v = {"fp": 0, "fn": 0, "tp": 2, "donor": 2}
        row = {"plain": {"separate": v, "prior": {"complete": 1}}}
        self.assertTrue(select(row))
        for key in v:
            row["plain"]["separate"] = {**v, key: 1}
            self.assertFalse(select(row))
        row["plain"]["separate"] = v
        row["plain"]["prior"]["complete"] = 0
        self.assertFalse(select(row))
