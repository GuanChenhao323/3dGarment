"""Check the public tables against the original validation and solver totals."""

import unittest

from tests.test_completed_tables import rows


def keyed(name, *keys):
    r = rows(name)
    d = {tuple(v[k] for k in keys): v for v in r}
    if len(d) != len(r):
        raise ValueError("Duplicate records")
    return d


class Declarations(unittest.TestCase):
    def test_stages(self):
        data = keyed("declaration_stages", "limit", "subset")
        ref = keyed("native_reference_tolerance", "support", "subset")["total", "all"]
        self.assertEqual(len(data), 21)
        for limit in (3, 10, 30):
            total = data[limit, "all"]
            self.assertEqual(
                total["decoded"], ref["over" if limit == 3 else f"over_{limit}"]
            )
            self.assertEqual(total["seams"], ref["seams"])
            for parts in [
                ("mismatch", "uncertain", "unflagged"),
                ("gather", "ease", "seam_equal"),
            ]:
                for k in (
                    "seams",
                    "spec",
                    "shard",
                    "shape",
                    "factor",
                    "decoded",
                    "changed",
                    "program_over",
                    "drift_over",
                ):
                    self.assertEqual(sum(data[limit, m][k] for m in parts), total[k])
        designs = rows("declaration_designs")
        self.assertEqual(len(designs), 3)
        self.assertEqual(
            next(t["decoded"] for t in designs if t["limit"] == 3),
            ref["n"] - ref["directed"],
        )
        for v in list(data.values()) + designs:
            for stage in ("spec", "shard", "shape", "factor"):
                self.assertEqual(
                    v[stage] + v[stage + "_new"] - v[stage + "_gone"], v["decoded"]
                )

    def test_causes(self):
        links = keyed("program_error_seams", "support", "subset", "scope")
        outcomes = keyed("geometry_controls_500", "support", "method")
        for x in rows("program_error_cases"):
            g, s = x["support"], x["subset"]
            z = outcomes[g, "separate"]
            v = links[g, s, "all"]
            if s == "all":
                for k in ("matched", "over"):
                    self.assertEqual(v[k], z[k])
            else:
                self.assertEqual(x["eligible"], z["complete"])
                self.assertEqual(x["failed"], z["complete"] - z["directed"])
            self.assertLessEqual(
                x["amount_only"] + x["role_only"] + x["closure_only"], x["failed"]
            )
            for parts in [
                ("flagged", "unflagged"),
                ("native", "consistent"),
                ("seam_equal", "ease", "gather"),
            ]:
                for k in (
                    "matched",
                    "over",
                    "missing",
                    "extra",
                    "reversed",
                    "amount",
                    "closure",
                ):
                    self.assertEqual(sum(links[g, s, t][k] for t in parts), v[k])
        for v in links.values():
            self.assertEqual(
                v["over"],
                sum(
                    v[k] for k in ("missing", "extra", "reversed", "amount", "closure")
                ),
            )

    def test_fixed_donor(self):
        d = keyed("feed_quantile_probe", "support", "subset", "method")
        t = keyed("program_error_seams", "support", "subset", "scope")
        for (g, s, m), x in d.items():
            self.assertLessEqual(x["independent_over"], x["best_over"])
            self.assertLessEqual(
                x["best_over"], min(x["median_over"], x["geometry_over"])
            )
            self.assertLessEqual(
                max(x["median_pass"], x["geometry_pass"]), x["best_pass"]
            )
            self.assertLessEqual(x["best_pass"], x["independent_pass"])
            self.assertLessEqual(x["independent_pass"], x["role_clean"])
            if m != "mixture":
                self.assertEqual(x["median_over"], t[g, s, "all"]["amount"])
                for k in (
                    "independent_pass",
                    "independent_over",
                    "median_pass",
                    "eligible",
                ):
                    self.assertEqual(x[k], d[g, s, "image"][k])

    def test_interval_evaluation(self):
        data = keyed("feed_interval_500", "support", "subset", "method")
        old = keyed("panel_context_500", "support", "subset", "method")
        self.assertEqual(len(data), 24)
        for (g, s, m), r in data.items():
            base = old[g, s, "base"]
            if m == "base":
                self.assertEqual(r, base)
            self.assertEqual(r["pinned"], base["matched"])
            self.assertEqual(
                r["pinned_over"], base["over"] - r["pinned_fix"] + r["pinned_harm"]
            )
            self.assertEqual(
                sum(
                    r[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                ),
                r["eligible"],
            )
            self.assertLessEqual(r["exact_verified"], r["verified"])
            self.assertLessEqual(r["verified"], min(r["t2"], r["complete"]))
        pairs = keyed("feed_interval_pairs", "support", "metric", "method", "control")
        self.assertEqual(len(pairs), 120)
        for (g, k, a, b), x in pairs.items():
            change = data[g, "all", a][k] - data[g, "all", b][k]
            self.assertEqual(x["higher"] + x["lower"] + x["tied"], x["n"])
            if k.endswith("_ppm"):
                self.assertLessEqual(abs(x["ppm"] - change), 1)
            else:
                self.assertEqual(round(1e6 * change / x["n"]), x["ppm"])

    def test_motion(self):
        scores = keyed("feed_interval_500", "support", "subset", "method")
        links = keyed("feed_interval_motion", "method", "subset")
        for (m, s), r in links.items():
            for a, b in (("draft", "realized"), ("realized", "actual")):
                self.assertEqual(r[a] + r[a + "_new"] - r[a + "_gone"], r[b])
            if s == "all":
                self.assertEqual(
                    r["matched"] - r["actual"], scores["total", "all", m]["useful"]
                )
                for k in ("matched", "actual", "draft", "realized"):
                    self.assertEqual(r[k], links[m, "modal"][k] + links[m, "other"][k])
            if s == "other":
                self.assertEqual(
                    r["matched"] - r["actual"],
                    scores["total", "all", m]["nonmodal_hit"],
                )
