"""Reconcile fixed-program interpolation against the earlier geometry endpoints."""

import unittest

from tests.test_completed_tables import rows, table


class Bounded(unittest.TestCase):
    def test_endpoints(self):
        original = table("completed_geometry_500", 60)
        original.update(table("completed_endpoint_500", 24))
        native = table("completed_native_500", 60)
        for (tag, name, _), r in table("bounded_ease_500", 48).items():
            arm, policy = name.split("_")
            z = original[tag, arm + "_pred", ""]
            self.assertEqual(
                r["n"],
                sum(
                    r[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                ),
            )
            for key in ("n", "valid", "matched", "complete"):
                self.assertEqual(r[key], z[key])
            self.assertEqual(r["over"], z["raw_over"] - r["fixed"] + r["harmed"])
            self.assertLessEqual(r["verified"], r["strict"])
            self.assertLessEqual(r["strict"], r["t2"])
            self.assertLessEqual(r["added"], r["positive"])
            self.assertLessEqual(r["positive"], r["ease"])
            if policy != "full":
                self.assertEqual(r["violating"], 0)
            if policy == "full":
                self.assertEqual(r["native"], native[tag, name, ""]["native"])
            if policy == "zero":
                self.assertEqual(r["moved"] + r["added"], 0)
            if policy in ("full", "zero"):
                baseline = original[tag, name, ""] if policy == "full" else z
                for k in baseline.keys() & r.keys() - {"method"}:
                    self.assertEqual(r[k], baseline[k], (name, tag, k))

    def test_pairs(self):
        t = table("bounded_ease_500", 48)
        seen = set()
        for r in rows("bounded_ease_pairs"):
            a, b = [t[r["support"], r[k], ""] for k in ("method", "control")]
            key = r["metric"]
            self.assertEqual(r["gain"] - r["loss"], a[key] - b[key])
            self.assertLessEqual(r["gain"] + r["loss"], r["n"])
            self.assertLessEqual(r["gain"] + r["loss"], a["moved"] + b["moved"])
            seen.add((r["support"], r["method"], r["control"], key))
        self.assertEqual(len(seen), 6 * 2 * 5 * 4)

    def test_directed_excess(self):
        t = table("bounded_ease_500", 48)
        audit = table("bounded_ease_audit", 8)
        for (tag, name, _), v in audit.items():
            arm = name.split("_")[0]
            zero = (tag, arm + "_zero", "")
            r = t[tag, name, ""]
            self.assertEqual(r["over"] - t[zero]["over"], v["harm"] - v["fix"])
            self.assertEqual(v["use"] - audit[zero]["use"], v["new_use"] - v["lost_use"])
            self.assertLessEqual(v["direct_fix"], v["fix"])
            self.assertLessEqual(v["direct_harm"], v["harm"])
            self.assertLessEqual(v["use"], v["aligned"])
            self.assertLessEqual(v["aligned"], v["matched_ease_calls"])
            self.assertLessEqual(v["matched_ease_calls"], r["ease"])
