"""Check local-ratio bounds against the independently archived stitched runs."""

import unittest

from tests.test_completed_tables import table


class Bounds(unittest.TestCase):
    def test_nested_relaxations(self):
        a = table("paired_runs", 36)
        b = table("run_ratio_bounds", 24)
        for (tag, scope, _), r in b.items():
            base = a[tag, "native_old", ""]
            if scope == "all":
                self.assertEqual(base["blocks"], r["blocks"])
                self.assertEqual(base["mixed_rule"], r["mixed"])
                self.assertEqual(base["has_mixed"], r["has_mixed"])
            for pre in ("", "has_"):
                x = [
                    r[pre + k]
                    for k in (
                        "fail_50",
                        "fail_80",
                        "fail_90",
                        "fail_100",
                        "zero_tol",
                        "mixed",
                        "blocks",
                    )
                ]
                self.assertEqual(x, sorted(x))
                if pre:
                    self.assertLessEqual(x[-1], r["n"])
            for k in (
                "blocks",
                "mixed",
                "zero_tol",
                "fail_100",
                "fail_90",
                "fail_80",
                "fail_50",
            ):
                self.assertLessEqual(r["has_" + k], r[k])
                for parent in (
                    ("valid", "smooth") if scope == "smooth_valid" else ("all",)
                ):
                    self.assertLessEqual(r[k], b[tag, parent, ""][k])
