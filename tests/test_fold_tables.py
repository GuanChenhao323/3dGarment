"""Cross-check public band ablation, swap and transfer results without access to private files."""

import unittest

from tests.test_declaration_tables import keyed

METHODS = ("base", "coarse", "multi", "shift")


class FoldTables(unittest.TestCase):
    def test_exchange(self):
        known = keyed("fold_known_exchange", "subset", "method")
        drawn = keyed("fold_drawn_exchange", "subset", "method")
        self.assertEqual(len(known), 12)
        self.assertEqual(len(drawn), 8)
        for (s, m), x in known.items():
            self.assertEqual(x["seams"], 228 if s == "all" else 164)
            if m != "low_whole":
                for k in ("groups", "designs", "hits", "mae_um"):
                    self.assertEqual(x[k], known[s, "whole"][k])
        for (s, m), x in drawn.items():
            self.assertLessEqual(x["designs"], x["sources"])
            self.assertLessEqual(x["sources"], x["repeated_designs"])
            self.assertLessEqual(x["groups"], x["repeated"])
            for k in (
                "keys",
                "repeated",
                "repeated_designs",
                "groups",
                "seams",
                "designs",
                "sources",
            ):
                self.assertEqual(x[k], drawn[s, "base"][k])
        for x in [*known.values(), *drawn.values()]:
            self.assertTrue(0 <= x["hits"] <= x["seams"])
            self.assertTrue(0 <= x["expected_hits_milli"] <= 1000 * x["seams"])
            for k in ("p_hits_ppm", "p_mae_ppm"):
                self.assertTrue(0 < x[k] <= 1000000)

    def test_fixed_seams(self):
        t = keyed("fold_transfer", "support", "subset", "method")
        self.assertEqual(len(t), 24)
        for (g, s, m), r in t.items():
            self.assertLessEqual(r["retained"], min(r["request"], r["solved"]))
            self.assertLessEqual(r["all_solved"], r["designs"])
            for k in ("n", "designs", "seams"):
                self.assertEqual(r[k], t[g, s, "base"][k])
            if g == "total":
                for k in (
                    "n",
                    "designs",
                    "seams",
                    "request",
                    "closed",
                    "solved",
                    "retained",
                    "all_solved",
                ):
                    self.assertEqual(
                        r[k], sum(t[u, s, m][k] for u in ("seen", "unseen"))
                    )
        pairs = keyed(
            "fold_transfer_pairs", "support", "subset", "method", "control", "metric"
        )
        self.assertEqual(len(pairs), 72)
        for (g, s, m, c, k), r in pairs.items():
            a, b = t[g, s, m], t[g, s, c]
            self.assertEqual(a[k] - b[k], r["gain"] - r["loss"])
            self.assertEqual(round(1e6 * (a[k] - b[k]) / a["seams"]), r["mean_ppm"])
            self.assertLessEqual(abs(a[k + "_um"] - b[k + "_um"] - r["mean_um"]), 1)

    def test_autonomous(self):
        scores = keyed("fold_bands_500", "support", "subset", "method")
        self.assertEqual(len(scores), 32)
        old = keyed("panel_context_500", "support", "subset", "method")
        fixed = keyed("fold_transfer", "support", "subset", "method")
        for (g, s, m), x in scores.items():
            self.assertIn(m, METHODS)
            b = old[g, s, "base"]
            if m == "base":
                self.assertEqual(x, b)
            self.assertEqual(x["pinned"], b["matched"])
            self.assertEqual(
                x["pinned_over"], b["over"] - x["pinned_fix"] + x["pinned_harm"]
            )
            self.assertEqual(
                sum(
                    x[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                ),
                x["eligible"],
            )
            self.assertLessEqual(x["exact_verified"], x["verified"])
            self.assertLessEqual(x["verified"], min(x["t2"], x["complete"]))
            if s == "all" and g in ("total", "seen", "unseen"):
                self.assertEqual(x["useful"], fixed[g, "all", m]["solved"])
                self.assertEqual(x["nonmodal_hit"], fixed[g, "other", m]["solved"])
        pairs = keyed("fold_bands_pairs", "support", "metric", "method", "control")
        self.assertEqual(len(pairs), 160)
        for (g, k, m, c), x in pairs.items():
            a, b = scores[g, "all", m], scores[g, "all", c]
            self.assertEqual(x["higher"] + x["lower"] + x["tied"], x["n"])
            if k.endswith("_ppm"):
                self.assertLessEqual(abs(x["ppm"] - a[k] + b[k]), 1)
            else:
                self.assertEqual(x["ppm"], round(1e6 * (a[k] - b[k]) / a["n"]))
                if k in ("complete", "verified", "t2", "exact_verified", "t1_fail"):
                    self.assertEqual(x["higher"] - x["lower"], a[k] - b[k])
