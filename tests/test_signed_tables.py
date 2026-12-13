"""Check signed feed comparisons from the four aggregate tables alone."""

import unittest

from tests.test_completed_tables import exact, rows, table


class SignedTables(unittest.TestCase):
    def test_training(self):
        data = rows("signed_feed_fit")
        self.assertEqual(len(data), 54)
        for m in ("coupled", "measured", "separate"):
            seq = [r for r in data if r["method"] == m]
            self.assertEqual([r["epoch"] for r in seq], list(range(1, 19)))
            for r in seq:
                self.assertEqual((r["n"], r["steps"], r["seams"]), (10000, 313, 301662))
                self.assertEqual(
                    (r["gathers"], r["clipped"]),
                    (56552, 24) if m == "measured" else (55096, 0),
                )

    def test_replay(self):
        t = table("signed_feed_500", 32)
        old = table("exposed_geometry", 48)
        op = table("guided_late", 2)
        for (tag, m, k), v in t.items():
            ref = t[tag, "prior", k]
            if k != "diagnostic":
                src = (
                    old[tag, "base_late", ""]
                    if k == "plain"
                    else op[tag, "teacher", ""]
                )
                for field, val in src.items():
                    if field != "method":
                        self.assertEqual(ref[field], val)
            self.assertEqual(v["eligible"], 2 if k == "diagnostic" else v["n"])
            self.assertEqual(
                v["eligible"],
                sum(
                    v[j]
                    for j in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                ),
            )
            self.assertEqual(v["pinned"], ref["matched"])
            self.assertEqual(
                v["pinned_over"], ref["over"] + v["pinned_harm"] - v["pinned_fix"]
            )
            self.assertEqual(v["predicted"], v["tp"] + v["fp"] + v["unmatched_called"])
            self.assertEqual(v["tp"] + v["fn"], ref["tp"] + ref["fn"])
            self.assertEqual(v["nonmodal"], ref["nonmodal"])
            self.assertLessEqual(
                v["nonmodal_hit"], min(v["nonmodal_donor"], v["useful"])
            )
            self.assertLessEqual(v["useful"], v["donor"])
            self.assertLessEqual(v["donor"], v["tp"])
            self.assertLessEqual(v["exact_verified"], v["verified"])
            self.assertLessEqual(v["verified"], v["strict"])
            self.assertLessEqual(v["strict"], min(v["complete"], v["t2"]))

    def test_designs(self):
        t = table("signed_feed_500", 32)
        d = table("signed_feed_stages", 28)
        for (tag, m, k), v in d.items():
            ref = t[tag, "prior", k]
            self.assertEqual(v["eligible"], ref["complete"])
            self.assertEqual(v["verified"], ref["verified"] + v["gained"] - v["lost"])
            self.assertLessEqual(v["verified"], t[tag, m, k]["verified"])
            self.assertLessEqual(v["all_pinned_ok"], v["gather_ok"])
            self.assertLessEqual(v["gather_ok"], v["role_ok"])
            self.assertLessEqual(v["role_ok"], v["eligible"])
            self.assertEqual(
                v["reference_gather"], d[tag, "prior", k]["reference_gather"]
            )
            if k == "open":
                z = t[tag, m, "diagnostic"]
                self.assertEqual(v["donor_over"], z["donor"] - z["useful"])
                self.assertEqual(v["missed"], z["fn"])
                self.assertEqual(v["extra"], z["fp"])
                self.assertEqual(v["reversed"], z["tp"] - z["donor"])
                self.assertEqual(v["verified"], z["verified"])

    def test_paired(self):
        t = table("signed_feed_500", 32)
        data = rows("signed_feed_pairs")
        self.assertEqual(len(data), 224)
        for r in data:
            a, b = [
                t[r["support"], r[key], r["policy"]] for key in ("method", "control")
            ]
            n, hi, lo, m = r["n"], r["higher"], r["lower"], r["metric"]
            self.assertEqual(n, hi + lo + r["tied"])
            self.assertEqual(n, a["n"])
            self.assertEqual(round(1e6 * exact(hi, lo)), r["p_ppm"])
            if m in ("verified", "strict", "exact_verified", "complete", "t2"):
                self.assertEqual(a[m] - b[m], hi - lo)
            self.assertLessEqual(
                abs(r["ppm"] - (a[m] - b[m]) * (1 if m.endswith("_ppm") else 1e6 / n)),
                1.01,
            )
