"""Reconcile every published panel quota contrast and the fixed image denominators."""

import unittest

from tests.test_completed_tables import exact, rows, table


class QuotaTables(unittest.TestCase):
    def test_coverage(self):
        quota = table("panel_quota", 36)
        capacity = table("panel_quota_capacity", 12)
        local = table("panel_interface_drawings", 18)
        ranking = table("panel_interface_ranking", 18)
        kernel = table("kernel_order_drawings", 18)
        for (tag, mode, _), r in quota.items():
            method, arm = mode.split("_")
            n = r["n"]
            self.assertEqual(
                n,
                r["valid"]
                + r["generation_rejected"]
                + r["relation_rejected"]
                + r["solver_failed"],
            )
            self.assertLessEqual(r["exact_verified"], min(r["exact"], r["verified"]))
            self.assertLessEqual(r["verified"], r["complete"])
            self.assertLessEqual(r["swaps"], r["added"])
            other = quota[tag, "native_" + arm, ""]
            for k in (
                "added",
                "pairs",
                "swaps",
                "over_cap",
                "any_exact",
                "any_oriented",
                "any_masks",
                "any_degrees",
                "any_both",
            ):
                self.assertEqual(r[k], other[k])
            before = quota[tag, method + "_local", ""]
            if arm == "quota":
                self.assertEqual(r["added"], before["added"])
                self.assertLessEqual(r["reserved_winner"], r["substitution"])
            eight = capacity[tag, "eight", ""]
            all_hosts = capacity[tag, "all_hosts", ""]
            self.assertEqual(eight["both"], ranking[tag, "local", ""]["uncapped_both"])
            for key in ("both", "degrees", "masks", "exact"):
                self.assertLessEqual(r[key], r["any_" + key])
                self.assertLessEqual(r["any_" + key], eight[key])
                self.assertLessEqual(eight[key], all_hosts[key])
                self.assertLessEqual(r["rescued_" + key], eight["recovered_" + key])
                self.assertLessEqual(
                    eight["recovered_" + key], all_hosts["recovered_" + key]
                )
            old = {
                "native_local": local[tag, "local", ""],
                "native_old": local[tag, "base", ""],
                "order_old": kernel[tag, "order", ""],
            }.get(mode)
            if old:
                for k in (
                    "exact",
                    "oriented",
                    "complete",
                    "t2",
                    "verified",
                    "exact_verified",
                    "iou_ppm",
                    "f1_ppm",
                    "changed",
                ):
                    self.assertEqual(r[k], old[k])

    def test_pairs(self):
        q = table("panel_quota", 36)
        pairs = rows("panel_quota_pairs")
        self.assertEqual(len(pairs), 486)
        self.assertEqual(
            len(
                {(z["support"], z["method"], z["control"], z["metric"]) for z in pairs}
            ),
            len(pairs),
        )
        for z in pairs:
            a = q[z["support"], z["method"], ""]
            b = q[z["support"], z["control"], ""]
            k = z["metric"]
            self.assertEqual(z["n"], a["n"])
            self.assertEqual(z["higher"] + z["lower"] + z["tied"], z["n"])
            self.assertEqual(round(1e6 * exact(z["higher"], z["lower"])), z["p_ppm"])
            if k.endswith("_ppm"):
                self.assertLessEqual(abs(a[k] - b[k] - z["ppm"]), 1)
            else:
                self.assertEqual(a[k] - b[k], z["higher"] - z["lower"])
                self.assertEqual(round(1e6 * (a[k] - b[k]) / a["n"]), z["ppm"])
