"""Check image interventions and reconcile pinned cohorts from aggregate records."""

import unittest

from tests.test_completed_tables import rows, table


class Interventions(unittest.TestCase):
    def test_ratios(self):
        t = table("signed_ratio_interventions", 8)
        d = table("signed_feed_stages", 28)["other", "separate", "plain"]
        for (_, m, policy), r in t.items():
            b = t["other", "predicted", policy]
            self.assertEqual(
                r["eligible"],
                d["role_ok"] - (d["gather_ok"] if policy == "failed" else 0),
            )
            self.assertEqual(r["valid"], r["eligible"])
            self.assertEqual(r["tp"], b["tp"])
            self.assertEqual(r["pinned"], b["pinned"])
            self.assertEqual(
                r["pinned_over"], b["pinned_over"] - r["pinned_fix"] + r["pinned_harm"]
            )
            self.assertLessEqual(r["projection_um_max"], 10000)
            self.assertLessEqual(r["verified"], r["t2"])
            if m == "solve_only":
                self.assertEqual(r["closure_um_max"], 0)
                self.assertEqual(r["pre_over"], b["pre_over"])
            if m == "grid":
                for key in (
                    "verified",
                    "exact_verified",
                    "pinned_over",
                    "pinned_ok",
                    "t2",
                ):
                    self.assertEqual(r[key], t["other", "both", policy][key])

    def test_image_probe(self):
        r = table("signed_ratio_interventions", 8)
        t = table("feed_image_probe", 20)
        s = table("signed_feed_500", 32)
        for (tag, m, k), v in t.items():
            p = s[tag, "separate", "plain"]
            count = {
                "all": p["tp"] + p["fn"],
                "nonmodal": p["nonmodal"],
                "directed": p["nonmodal_donor"],
                "unseen": p["nonmodal_donor"],
                "failed": r["other", "predicted", "failed"]["tp"],
            }[k]
            self.assertEqual(v["gathers"], count)
            self.assertLessEqual(v["hits"], count)
            self.assertLessEqual(v["changed"], count)
            self.assertLessEqual(v["all_hit"], v["designs"])
            self.assertLessEqual(v["designs"], v["eligible"])
            self.assertEqual(v["designs"], t[tag, "image", k]["designs"])
            if m == "image":
                self.assertEqual(v["changed"], 0)
        tests = rows("feed_image_pairs")
        self.assertEqual(len(tests), 45)
        for v in tests:
            self.assertEqual(
                v["designs"], t[v["support"], v["method"], v["policy"]]["designs"]
            )
            self.assertLessEqual(v["higher"] + v["lower"], v["designs"])
