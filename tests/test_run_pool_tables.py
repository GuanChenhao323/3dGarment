"""Check shared seam groups, local transfer and paired design units."""

import unittest

from tests.test_completed_tables import exact, table


class PoolTables(unittest.TestCase):
    def test_transfer(self):
        bounds = table("run_ratio_bounds", 24)
        tr = table("run_transfer", 42)
        for (tag, _m, _), r in tr.items():
            b = bounds[tag, "all", ""]
            self.assertEqual(r["critical"], b["fail_50"])
            self.assertEqual(r["eligible"], b["has_fail_50"])
            self.assertEqual(r["critical"], 2 * r["eligible"])
            self.assertLessEqual(r["all_solved"], r["solved_design"])
            self.assertEqual(r["solved"], r["solved_design"] + r["all_solved"])
            self.assertLessEqual(r["solved"], r["matched"])
            self.assertLessEqual(r["matched"], r["critical"])
            self.assertLessEqual(2 * r["matched"], r["matched_parts"])
            self.assertLessEqual(2 * r["solved"], r["solved_parts"])
            self.assertLessEqual(r["roles_solved"], min(r["roles"], r["solved"]))
            self.assertLessEqual(r["adjacent_solved"], min(r["adjacent"], r["solved"]))

    def test_equal_totals(self):
        pool = table("run_pool", 24)
        tr = table("run_transfer", 42)
        for key, r in pool.items():
            b = tr[key]
            for k in ("eligible", "critical", "matched"):
                self.assertEqual(r[k], b[k])
            for k in ("solved", "all_solved"):
                self.assertEqual(r["local_" + k], b[k])
            for m in ("local_", "pool_"):
                self.assertLessEqual(r[m + "solved"], r["matched"])
                self.assertLessEqual(2 * r[m + "all_solved"], r[m + "solved"])
                self.assertLessEqual(r[m + "peak_um"], 10000)
            for k in ("all_solved", "directed"):
                up, down = r["gain_" + k], r["loss_" + k]
                self.assertLessEqual(up + down, r["changed"])
                self.assertEqual(r["local_" + k] - r["pool_" + k], up - down)
                self.assertEqual(r["p_" + k + "_ppm"], round(1e6 * exact(up, down)))
            if r["eligible"]:
                self.assertEqual(
                    r["delta_ppm"],
                    round(
                        1e6
                        * (r["gain_all_solved"] - r["loss_all_solved"])
                        / r["eligible"]
                    ),
                )
