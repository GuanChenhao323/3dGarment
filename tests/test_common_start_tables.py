"""Check independent whole-design metrics against matching and solver archives."""

import unittest

from tests.test_completed_tables import exact, rows, table


class CommonStart(unittest.TestCase):
    def test_same_inputs(self):
        z = table("common_start", 48)
        baseline = table("geometry_controls_500", 48)
        fixed = table("run_pool", 24)
        whole = table("run_pool_whole", 48)
        for (tag, m, _), r in z.items():
            raw = z[tag, "raw", ""]
            for k in (
                "n",
                "valid",
                "generation_rejected",
                "complete",
                "matched",
                "nonmodal",
            ):
                self.assertEqual(r[k], raw[k])
            self.assertEqual(r["valid"] + r["generation_rejected"], r["n"])
            self.assertEqual(r["over"], raw["over"] - r["fixed"] + r["harmed"])
            self.assertEqual(
                r["over"], r["plain_bad"] + r["gather_bad"] + r["other_bad"]
            )
            self.assertLessEqual(r["nonmodal_bad"], min(r["nonmodal"], r["gather_bad"]))
            self.assertLessEqual(r["peak_um"], 10000)
            self.assertLessEqual(r["verified"], min(r["strict"], r["directed"]))
            if m in ("raw", "post"):
                for k in (
                    "complete",
                    "matched",
                    "over",
                    "t2",
                    "fixed",
                    "harmed",
                    "verified",
                    "iou_ppm",
                    "f1_ppm",
                    "exact_verified",
                ):
                    self.assertEqual(r[k], baseline[tag, m, ""][k])
        for (tag, m, _), r in whole.items():
            name = m.removesuffix("_pool")
            same = m == name
            common = z[tag, name, ""]
            a = fixed[tag, name, ""]
            prefix = "local_" if same else "pool_"
            self.assertEqual(a[prefix + "over"], r["over"])
            self.assertEqual(a[prefix + "directed"], r["directed"])
            self.assertLessEqual(
                r["verified"], min(r["t2"], r["directed"], r["complete"])
            )
            for k in (
                r
                if same
                else ("matched", "complete", "n", "valid", "generation_rejected")
            ):
                self.assertEqual(r[k], common[k])

    def test_pairs(self):
        for name, n in (("common_start", 384), ("run_pool_whole", 240)):
            aggregate = table(name, 48)
            data = rows(name + "_pairs")
            self.assertEqual(len(data), n)
            self.assertEqual(
                len(
                    {
                        (r["support"], r["method"], r["control"], r["metric"])
                        for r in data
                    }
                ),
                n,
            )
            for r in data:
                a = aggregate[r["support"], r["method"], ""]
                b = aggregate[r["support"], r["control"], ""]
                k = r["metric"]
                self.assertEqual(r["n"], a["n"])
                self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
                self.assertEqual(
                    round(1e6 * exact(r["higher"], r["lower"])), r["p_ppm"]
                )
                if k.endswith("_ppm"):
                    self.assertLessEqual(abs(a[k] - b[k] - r["ppm"]), 1)
                else:
                    if k not in ("over", "gather_bad", "plain_bad", "nonmodal_bad"):
                        self.assertEqual(a[k] - b[k], r["higher"] - r["lower"])
                    self.assertEqual(round(1e6 * (a[k] - b[k]) / r["n"]), r["ppm"])
