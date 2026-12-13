"""Check the published paired counts across proposal, selection and independent scoring."""

import unittest

from tests.test_completed_tables import table


class PanelPaths(unittest.TestCase):
    def test_capacity(self):
        cap = table("ring_capacity", 24)
        choices = table("panel_path_topology", 18)
        for (g, m, _), r in cap.items():
            self.assertLessEqual(r["exact"], r["masks"])
            self.assertLessEqual(r["masks"], r["profiles"])
            self.assertLessEqual(r["profiles"], min(r["degrees"], r["sizes"]))
            self.assertLessEqual(r["degrees"], r["same_budget"])
            self.assertLessEqual(r["same_budget"], r["panels"])
            self.assertLessEqual(r["panels"], r["valid"])
            for j in ("sizes", "masks", "degrees", "profiles"):
                self.assertLessEqual(r[j], r["mix_" + j])
                self.assertLessEqual(r["mix_" + j], r["n"])
            if m == "expanded":
                b = choices[g, "base", ""]
                for j in ("masks", "degrees", "exact"):
                    self.assertEqual(r[j], b["any_" + j])

    def test_rescoring(self):
        proposals = table("panel_path_topology", 18)
        old = table("panel_path_drawings", 18)
        kernel = table("graph_kernel_choices", 48)
        for k, r in proposals.items():
            g, m, _ = k
            self.assertLessEqual(r["added"], 64 * r["n"])
            self.assertLessEqual(r["any_serial"], r["reachable"])
            for j in ("exact", "both", "oriented", "degrees", "masks", "serial"):
                base = proposals[g, "base", ""]
                self.assertEqual(r[j], base[j] + r["gain_" + j] - r["loss_" + j])
                self.assertEqual(r["any_" + j], base["any_" + j] + r["new_" + j])
                self.assertLessEqual(r[j], r["any_" + j])
            for j in ("exact", "oriented", "changed"):
                self.assertEqual(old[k][j], r[j])
            if m in ("base", "typed"):
                name = "native_old" if m == "base" else "native_expanded"
                for j in ("exact", "oriented", "masks", "degrees", "both"):
                    self.assertEqual(kernel[g, name, ""][j], r[j])
        for (g, m, _), r in kernel.items():
            arm, mode = m.split("_")
            for j in ("exact", "oriented"):
                for c, p in (("native_" + mode, ""), (arm + "_old", "expand_")):
                    self.assertEqual(
                        r[j],
                        kernel[g, c, ""][j] + r[p + "gain_" + j] - r[p + "loss_" + j],
                    )

    def test_verification(self):
        kernel = table("graph_kernel_choices", 48)
        old = table("panel_path_drawings", 18)
        orders = table("kernel_order_drawings", 18)
        for (g, m, _), r in orders.items():
            self.assertEqual(
                r["valid"]
                + r["generation_rejected"]
                + r["relation_rejected"]
                + r["solver_failed"],
                r["n"],
            )
            self.assertLessEqual(r["exact_verified"], min(r["verified"], r["exact"]))
            self.assertLessEqual(r["verified"], min(r["complete"], r["t2"]))
            for j in (
                "exact",
                "oriented",
                "complete",
                "t2",
                "verified",
                "exact_verified",
            ):
                self.assertEqual(
                    r[j], old[g, "base", ""][j] + r["gain_" + j] - r["loss_" + j]
                )
            if m != "base":
                self.assertEqual(r["oriented"], kernel[g, "hybrid_old", ""]["oriented"])
            if m == "hybrid":
                self.assertEqual(r["exact"], kernel[g, "hybrid_old", ""]["exact"])

    def test_breakdown(self):
        d = table("kernel_order_drawings", 18)
        for k, r in table("kernel_order_stages", 18).items():
            self.assertEqual(r["oriented"], d[k]["oriented"])
            self.assertEqual(r["exact"], d[k]["exact"])
            self.assertEqual(
                r["oriented"], r["gap_location"] + r["gap_count"] + r["exact"]
            )
            self.assertEqual(
                r["oriented"],
                sum(
                    r[f]
                    for f in (
                        "partial",
                        "directed_fail",
                        "cut_fail",
                        "rematch_fail",
                        "checker_fail",
                        "verified",
                    )
                ),
            )
            self.assertEqual(
                d[k]["verified"], r["verified"] + r["verified_without_order"]
            )
            self.assertLessEqual(r["exact_partial"], min(r["exact"], r["partial"]))
        from tests.test_completed_tables import rows

        tests = rows("kernel_order_pairs")
        self.assertEqual(len(tests), 96)
        for r in tests:
            a, b = [d[r["support"], r[m], ""] for m in ("method", "control")]
            k = r["metric"]
            self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
            if k.endswith("_ppm"):
                self.assertLessEqual(abs(a[k] - b[k] - r["ppm"]), 1)
            else:
                self.assertEqual(a[k] - b[k], r["higher"] - r["lower"])
