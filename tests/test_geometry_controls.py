"""Check public development counts without access to any design or prediction."""

import unittest

from tests.test_completed_tables import rows, table


class Controls(unittest.TestCase):
    def setUp(self):
        self.d = table("geometry_controls_500", 48)

    def test_conservation(self):
        for (g, _, _), r in self.d.items():
            self.assertEqual(
                r["valid"]
                + r["generation_rejected"]
                + r["solver_failed"]
                + r["relation_rejected"],
                r["n"],
            )
            self.assertLessEqual(r["exact_verified"], r["verified"])
            self.assertLessEqual(r["verified"], r["strict"])
            self.assertLessEqual(r["strict"], min(r["t2"], r["complete"]))
            ref = self.d[g, "prior", ""]
            self.assertEqual(r["pinned"], ref["pinned"])
            self.assertEqual(
                r["pinned_over"],
                ref["pinned_over"] - r["pinned_fix"] + r["pinned_harm"],
            )

    def test_paired(self):
        d = rows("geometry_controls_pairs")
        self.assertEqual(len(d), 320)
        for r in d:
            a, b = [self.d[r["support"], r[m], ""] for m in ("method", "control")]
            j = r["metric"]
            self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
            diff = a[j] - b[j]
            if j.endswith("_ppm"):
                self.assertLessEqual(abs(diff - r["ppm"]), 1)
            else:
                self.assertEqual(round(diff * 1e6 / r["n"]), r["ppm"])
                if j not in ("over", "pinned_over", "pinned_harm"):
                    self.assertEqual(r["higher"] - r["lower"], diff)

    def test_defaults(self):
        d = rows("geometry_t2_attribution")
        self.assertEqual(len(d), 12)
        for m in ("equal", "separate"):
            original = self.d["total", m, ""]
            a = next(r for r in d if r["method"] == m and r["subset"] == "all")
            b = [r for r in d if r["method"] == m and r["subset"] != "all"]
            for k in ("valid", "verified", "t2", "complete"):
                self.assertEqual(a[k], original[k])
            for k in (
                "eligible",
                "valid",
                "t2",
                "verified",
                "complete",
                "matched_clean",
                "default_fail",
                "other_fail",
                "t2_only",
                "verified_only",
                "default_on_loss",
                "unmatched",
            ):
                self.assertEqual(a[k], sum(r[k] for r in b))
            for r in b:
                self.assertEqual(
                    r["matched_clean"], r["default_fail"] + r["other_fail"] + r["t2"]
                )
                self.assertLessEqual(r["default_on_loss"], r["default_fail"])

    def test_exports(self):
        d = rows("geometry_control_exports")
        self.assertEqual(len(d), 24)
        for m in {r["method"] for r in d}:
            ref = self.d["total", m, ""]
            arms = [r for r in d if r["method"] == m]
            self.assertEqual(
                {r["metric"] for r in arms}, {"metric", "mesh25", "mesh10"}
            )
            for r in arms:
                self.assertEqual(r["n"], 500)
                self.assertEqual(ref["verified"], r["verified"])
                self.assertEqual(arms[0]["all_pass"], r["all_pass"])
                self.assertLessEqual(r["all_pass"], r["passed"])
                self.assertLessEqual(
                    r["passed"] + r["failures"] + max(r["issues"], r["affected"]),
                    r["verified"],
                )
                self.assertLessEqual(r["affected"], r["over"])
                self.assertEqual(r["changed"], 0)
