"""Public checks for correspondence ambiguity and the panel context ablation."""

import unittest

from tests.test_completed_tables import rows, table


class PanelContextTables(unittest.TestCase):
    def test_context(self):
        r = rows("panel_context_500")
        t = {(x["support"], x["subset"], x["method"]): x for x in r}
        self.assertEqual(len(t), len(r))
        self.assertEqual(len(t), 40)
        for (group, subset, method), x in t.items():
            base = t[group, subset, "base"]
            self.assertEqual(x["pinned"], base["matched"])
            self.assertEqual(
                x["pinned_over"], base["over"] - x["pinned_fix"] + x["pinned_harm"]
            )
            self.assertEqual(x["raw_over"] - x["fixed"] + x["harmed"], x["over"])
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
            self.assertLessEqual(x["verified"], min(x["complete"], x["t2"]))
            if subset == "exact":
                self.assertEqual(x["verified"], x["exact_verified"])
            if group == "total" and subset == "all":
                for k in (
                    "verified",
                    "complete",
                    "t2",
                    "matched",
                    "pinned",
                    "eligible",
                ):
                    self.assertEqual(
                        x[k], sum(t[g, subset, method][k] for g in ("seen", "unseen"))
                    )
        pairs = rows("panel_context_pairs")
        self.assertEqual(
            len(
                {(x["support"], x["method"], x["control"], x["metric"]) for x in pairs}
            ),
            180,
        )
        for p in pairs:
            a, b = [t[p["support"], "all", p[k]] for k in ("method", "control")]
            self.assertEqual(p["higher"] + p["lower"] + p["tied"], p["n"])
            k = p["metric"]
            delta = a[k] - b[k]
            if k.endswith("_ppm"):
                self.assertLessEqual(abs(delta - p["ppm"]), 1)
            else:
                self.assertEqual(round(delta * 1e6 / p["n"]), p["ppm"])
                if k not in ("over", "pinned_over"):
                    self.assertEqual(delta, p["higher"] - p["lower"])

    def test_ties(self):
        t = table("optimal_panel_maps", 12)
        perm = table("panel_permutations", 8)
        for (g, m, _), r in t.items():
            for k in ("complete", "directed"):
                lo, hi = r["lower_" + k], r["upper_" + k]
                self.assertEqual(hi - lo, r["variable_" + k])
                self.assertLessEqual(hi - lo, r["ambiguous"])
                self.assertEqual(
                    r[k] + r["gain_" + k] - r["loss_" + k], r["placed_" + k]
                )
                for name in (k, "placed_" + k):
                    self.assertTrue(lo <= r[name] <= hi <= r["eligible"])
                if m != "equal":
                    p = perm[g, m, ""]
                    self.assertEqual(p[k], r[k])
                    self.assertTrue(lo <= p["min_" + k] <= p["max_" + k] <= hi)
        for r in rows("optimal_panel_bounds"):
            a, b = [t[r["support"], m, ""] for m in ("separate", "equal")]
            for k in ("complete", "directed"):
                self.assertEqual(r["min_delta_" + k], a["lower_" + k] - b["upper_" + k])
                self.assertEqual(r["max_delta_" + k], a["upper_" + k] - b["lower_" + k])
                self.assertEqual(r["base_delta_" + k], a[k] - b[k])

    def test_native(self):
        t = table("geometry_controls_500", 48)
        maps = table("optimal_panel_maps", 12)
        strata = rows("native_reference_strata")
        for r in rows("native_reference_tolerance"):
            g = r["support"]
            for suffix, field in [("", "seams"), ("_over", "over")]:
                self.assertEqual(
                    sum(r[k + suffix] for k in ("seam_equal", "ease", "gather")),
                    r[field],
                )
            self.assertTrue(r["over"] >= r["over_5"] >= r["over_10"] >= r["over_30"])
            self.assertEqual(
                r["directed"] - r["directed_without_t2"],
                r["t2"] - r["t2_without_directed"],
            )
            if r["subset"] == "exact":
                self.assertEqual(r["directed"], maps[g, "reference", ""]["directed"])
                continue
            s = {v["subset"]: v for v in strata if v["support"] == g}
            self.assertEqual(s["clean"]["eligible"], r["directed"])
            self.assertEqual(sum(x["eligible"] for x in s.values()), r["n"])
            for k in ("verified", "exact_verified", "t2", "strict", "complete"):
                for m in ("equal", "separate"):
                    self.assertEqual(
                        sum(x[m + "_" + k] for x in s.values()), t[g, m, ""][k]
                    )
                for x in s.values():
                    self.assertEqual(
                        x["equal_" + k] + x["gain_" + k] - x["loss_" + k],
                        x["separate_" + k],
                    )
