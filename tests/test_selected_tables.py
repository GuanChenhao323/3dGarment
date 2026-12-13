"""Reconcile public development aggregates without loading private garments."""

import unittest

from tests.test_completed_tables import rows, table


class Confidence(unittest.TestCase):
    def test_evidence(self):
        scores = table("selected_ease_500", 60)
        prior = table("bounded_ease_500", 48)
        audit = table("bounded_ease_audit", 8)
        for (tag, m, _), r in scores.items():
            arm, k = m.split("_")
            z = scores[tag, arm + "_zero", ""]
            self.assertEqual(
                r["n"],
                sum(
                    r[j]
                    for j in (
                        "valid",
                        "solver_failed",
                        "generation_rejected",
                        "relation_rejected",
                    )
                ),
            )
            self.assertEqual(r["over"] - z["over"], r["harm"] - r["fix"])
            self.assertEqual(r["use"] - z["use"], r["new_use"] - r["lost_use"])
            self.assertEqual(r["harm"], r["call_harm"] + r["collateral"])
            self.assertLessEqual(r["aligned_harm"], r["call_harm"])
            self.assertLessEqual(r["verified"], r["strict"])
            if k in ("full", "zero"):
                base = prior[tag, m, ""]
                for key in base.keys() & r.keys():
                    self.assertEqual(r[key], base[key])
                if tag == "total":
                    a = audit[tag, m, ""]
                    for key in ("fix", "harm", "use", "new_use", "lost_use"):
                        self.assertEqual(r[key], a[key])
                    self.assertEqual(r["aligned_harm"], a["direct_harm"])
        groups = rows("selected_ease_confidence")
        self.assertEqual(len(groups), 24)
        for r in groups:
            self.assertEqual(
                sum(r[k] for k in ("unmatched", "wrong", "reversed", "aligned")),
                r["calls"],
            )
            self.assertLessEqual(r["overshoot"], r["aligned"])
        for (tag, name, _), r in scores.items():
            if not name.endswith("_full"):
                continue
            pair = [
                a
                for a in groups
                if a["support"] == tag and a["method"] == name.split("_")[0]
            ]
            self.assertEqual({a["subset"] for a in pair}, {"high", "low"})
            for j in ("new_use", "lost_use", "use", "harm", "calls"):
                expected = (
                    prior[tag, name, ""]["ease"]
                    if j == "calls"
                    else r["call_harm" if j == "harm" else j]
                )
                self.assertEqual(sum(a[j] for a in pair), expected)

    def test_contrasts(self):
        scores = table("selected_ease_500", 60)
        seen = set()
        for r in rows("selected_ease_pairs"):
            a, b = [scores[r["support"], r[k], ""] for k in ("method", "control")]
            key = r["metric"]
            self.assertEqual(a[key] - b[key], r["gain"] - r["loss"])
            self.assertLessEqual(r["loss"] + r["gain"], a["n"])
            seen.add((r["support"], r["method"], r["control"], key))
        self.assertEqual(len(seen), 6 * 2 * 9 * 4)

    def test_coverage(self):
        base = table("completed_structure_500", 24)
        records = table("unseen_candidates", 6)
        for (tag, m, k), v in records.items():
            self.assertEqual(v["n"], 93)
            self.assertLessEqual(v["complete"], v["drawn"])
            self.assertLessEqual(v["drawn"], v["count"])
            self.assertLessEqual(v["count"], v["present"])
            for f in ("pred", "full", "oracle", "exact_complete"):
                self.assertLessEqual(v[f], v["complete"])
            if m == "union":
                for f in ("count", "exact", "complete", "full", "pred", "oracle"):
                    a, b = [records[tag, j, k][f] for j in ("plain", "joint")]
                    self.assertLessEqual(max(a, b), v[f])
                    self.assertLessEqual(v[f], a + b)
            else:
                old = base[tag, m, "mean" if k == "picked" else "any"]
                self.assertEqual(v["count"], old["stitches"])
                self.assertEqual(v["exact"], old["exact"])
                self.assertEqual(v["present"], old["valid"])
                if k == "any":
                    self.assertEqual(v["paths"], old["paths"])
                else:
                    self.assertEqual(
                        v["complete"],
                        table("bounded_ease_500", 48)[tag, m + "_zero", ""]["complete"],
                    )

    def test_protection(self):
        t = table("selected_ease_500", 60)
        for (tag, m, _), r in table("protected_ease_500", 12).items():
            zero = t[tag, m + "_zero", ""]
            gate = t[tag, m + "_gate", ""]
            self.assertEqual(r["over"] - zero["over"], r["harm"] - r["fix"])
            self.assertEqual(r["use"] - zero["use"], r["new_use"] - r["lost_use"])
            for key in ("harm", "fix", "new_use", "lost_use", "collateral"):
                self.assertLessEqual(r[key], gate[key])
            for k, base in (("zero", zero), ("gate", gate)):
                for f in ("verified", "exact_verified", "t2"):
                    self.assertEqual(
                        r[f] - base[f], r[f + "_gain_" + k] - r[f + "_loss_" + k]
                    )
            self.assertLessEqual(r["reverted"], r["crossed"])
        for r in rows("selected_ease_decisions"):
            m = r["method"]
            self.assertEqual(
                r["gain"] - r["loss"],
                t["total", m + "_gate", ""]["verified"]
                - t["total", m + "_zero", ""]["verified"],
            )
        for m in ("joint", "plain"):
            issues = [r for r in rows("selected_ease_harm") if r["method"] == m]
            self.assertEqual(
                sum(r["harms"] for r in issues), t["total", m + "_gate", ""]["harm"]
            )
            for r in issues:
                self.assertEqual(
                    sum(r[k] for k in ("type", "side", "amount", "same")), r["harms"]
                )

    def test_radius(self):
        (r,) = rows("unseen_radius")
        u = table("unseen_candidates", 6)["unseen_other", "union", "any"]
        self.assertEqual(r["complete_paths"], u["paths_complete"])
        self.assertLessEqual(r["relaxed"], r["isolated"])
        self.assertLessEqual(r["isolated"], r["outside"])
        self.assertLessEqual(r["outside"], r["complete_paths"])
        self.assertLessEqual(r["unreachable"], r["outside"])
        self.assertEqual(r["oracle_over"], r["complete_paths"])
