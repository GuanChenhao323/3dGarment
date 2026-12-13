"""Reconcile published exposure and image guidance tables without private drawings."""

import unittest

from tests.test_completed_tables import rows, table


class Exposure(unittest.TestCase):
    def test_training(self):
        (r,) = rows("context_training")
        self.assertLessEqual(r["exposed"] + r["exact"], r["valid"])
        self.assertLessEqual(r["valid"], r["n"])
        self.assertLessEqual(r["exposed"], r["replaced"])
        self.assertLessEqual(r["replaced"], r["panels"])
        self.assertGreaterEqual(r["vertices"], 3 * r["replaced"])
        self.assertEqual(r["n"], 10000)

    def test_structure(self):
        t = table("guided_structure", 48)
        old = table("completed_structure_500", 24)
        for (tag, m, k), v in t.items():
            if m == "plain":
                self.assertEqual(v, old[tag, m, k])
            self.assertLessEqual(v["exact"], v["oriented"])
            self.assertLessEqual(v["oriented"], v["stitches"])
            self.assertLessEqual(v["stitches"], v["valid"])
            self.assertLessEqual(v["valid"], v["n"])
        for r in rows("guided_structure_pairs"):
            a, b = [t[r["support"], r[k], r["policy"]] for k in ("method", "control")]
            self.assertEqual(r["higher"] - r["lower"], a[r["metric"]] - b[r["metric"]])
        c = rows("guided_coverage")
        self.assertEqual(len(c), 54)
        for r in c:
            tag, m, f = r["support"], r["method"], r["metric"]
            self.assertEqual(t[tag, m, "mean"][f], r["new_selected"])
            self.assertEqual(t[tag, "plain", "mean"][f], r["old_selected"])
            self.assertEqual(
                r["new_selected"] - r["old_selected"],
                r["gain_inside"] + r["gain_outside"] - r["loss"],
            )
            self.assertEqual(r["any_union"], t[tag, "plain", "any"][f] + r["any_new"])
            self.assertLessEqual(r["gain_outside"], r["any_new"])
            self.assertLessEqual(r["any_union"], r["n"])

    def test_geometry(self):
        t = table("exposed_geometry", 48)
        old = table("completed_geometry_500", 60)
        for (tag, m, _), v in t.items():
            if m in ("base_free", "base_late"):
                a = old[tag, m.replace("base_", "old_"), ""]
                for k in v.keys() - {"method"}:
                    self.assertEqual(a[k], v[k])
            self.assertEqual(
                sum(
                    v[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                ),
                v["n"],
            )
            self.assertEqual(v["over"], v["raw_over"] - v["fixed"] + v["harmed"])
            self.assertLessEqual(v["verified"], v["strict"])
            self.assertLessEqual(v["exact_verified"], v["verified"])
            if m.endswith("_eq"):
                for key in v:
                    if key.startswith("raw_"):
                        self.assertEqual(v[key], t[tag, m[:-3], ""][key])
        for r in rows("exposed_geometry_pairs"):
            a, b = [t[r["support"], r[k], ""] for k in ("method", "control")]
            if not r["metric"].endswith("_ppm"):
                self.assertEqual(
                    r["ppm"], round((a[r["metric"]] - b[r["metric"]]) * 1e6 / r["n"])
                )

    def test_unseen(self):
        orig = table("unseen_candidates", 6)
        new = table("exposed_candidates", 6)
        for k, v in orig.items():
            for col in (
                "paths",
                "count",
                "drawn",
                "exact",
                "paths_count",
                "paths_exact",
            ):
                self.assertEqual(v[col], new[k][col])
        for r in rows("exposed_candidate_changes"):
            k = (r["support"], r["method"], "any")
            self.assertEqual(orig[k]["paths_complete"], r["kept"] + r["lost"])
            self.assertEqual(new[k]["paths_complete"], r["kept"] + r["gained"])
            self.assertLessEqual(r["feasible"], new[k]["paths_complete"])
        guide = table("guided_structure", 48)["unseen_other", "open", "mean"]
        for r in rows("guided_late"):
            self.assertEqual(r["valid"], guide["valid"])
            self.assertLessEqual(r["complete"], guide["stitches"])
            self.assertLessEqual(r["exact_verified"], guide["exact"])
            self.assertEqual(r["over"], r["raw_over"] - r["fixed"] + r["harmed"])

    def test_guided_errors(self):
        cases = rows("guided_issues")
        late = table("guided_late", 2)
        diag = table("guided_interventions", 8)
        for m in ("teacher", "exposed"):
            v = [r for r in cases if r["method"] == m]
            self.assertEqual(sum(r["designs"] for r in v), 93)
            eligible = sum(r["complete"] for r in v)
            self.assertEqual(eligible, late["unseen_other", m, ""]["complete"])
            self.assertEqual(
                sum(r["over"] for r in v), diag["unseen_other", m, "original"]["over"]
            )
            for k in ("original", "amount", "role", "both"):
                z = diag["unseen_other", m, k]
                self.assertEqual(z["eligible"], eligible)
                self.assertLessEqual(z["exact_verified"], z["verified"])
                self.assertLessEqual(z["verified"], z["complete"])
                self.assertLessEqual(z["complete"], z["eligible"])
