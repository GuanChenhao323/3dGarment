"""Check that relaxing subdivisions never changes stored exact scores."""

import unittest

from tests.test_completed_tables import table


class RunTables(unittest.TestCase):
    def test_refinements(self):
        rows = table("paired_runs", 36)
        baseline = table("panel_quota", 36)
        for key, r in rows.items():
            tag, m, _ = key
            self.assertEqual(r["exact"], baseline[key]["exact"])
            self.assertEqual(r["any_exact"], baseline[key]["any_exact"])
            self.assertEqual(r["rescued_counts"], baseline[key]["rescued_both"])
            self.assertLessEqual(r["rescued_joint"], r["rescued_counts"])
            self.assertLessEqual(r["mixed_type"], r["mixed_rule"])
            self.assertLessEqual(r["mixed_rule"], r["blocks"])
            self.assertLessEqual(2 * r["blocks"], r["inside"])
            self.assertLessEqual(r["has_mixed"], r["has_block"])
            self.assertLessEqual(r["outside_occupied"], r["outside"])
            self.assertLessEqual(r["outside_equal"], r["outside"])
            for prefix in ("", "any_"):
                self.assertLessEqual(
                    r[prefix + "exact"], min(r[prefix + "free"], r[prefix + "paired"])
                )
                self.assertLessEqual(
                    max(r[prefix + "free"], r[prefix + "paired"]), r[prefix + "joint"]
                )
                self.assertLessEqual(r[prefix + "joint"], r["n"])
            for f in ("exact", "paired", "free", "joint"):
                self.assertLessEqual(r[f], r["any_" + f])
                self.assertEqual(
                    r["any_" + f],
                    rows[tag, "native_" + m.split("_")[1], ""]["any_" + f],
                )
            for f in (
                "outside",
                "blocks",
                "mixed_type",
                "mixed_rule",
                "has_block",
                "has_mixed",
            ):
                self.assertEqual(r[f], rows[tag, "native_old", ""][f])
            self.assertEqual(r["joint"] - r["free"], r["gain"])
            self.assertEqual(r["any_joint"] - r["any_free"], r["list_gain"])
            self.assertLessEqual(r["gain_verified"], r["gain_complete"])
            self.assertLessEqual(r["gain_complete"], r["gain"])
