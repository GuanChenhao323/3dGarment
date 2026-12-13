"""Consistency checks using only released aggregates."""

import csv
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1] / "reports"
ARMS = {"direct", "local", "adjacent", "permuted"}


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


class IncidentTables(TestCase):
    def test_factorial(self):
        rows = read("instruction_joint_111")
        checks = read("instruction_conflicts_111")
        for subset, n in (("other", 93), ("remaining", 18)):
            for side in ("drawn", "source"):
                group = {
                    r["method"]: r
                    for r in rows
                    if r["subset"] == subset and r["scope"] == side
                }
                self.assertEqual(len(group), 9)
                ref = group["declared"]["joint"]
                for m, r in group.items():
                    self.assertEqual(r["cases"], n)
                    self.assertEqual(r["gain"] + r["loss"] + r["tie"], n)
                    self.assertEqual(
                        r["joint"], group["predicted"]["joint"] + r["gain"] - r["loss"]
                    )
                    self.assertLessEqual(r["joint"], ref)
                    if m != "modal":
                        self.assertEqual(r["loss"], 0)
                for r in checks:
                    if r["subset"] != subset or r["scope"] != side:
                        continue
                    keep = "_".join(
                        k for k in ("amount", "role", "ease") if k != r["metric"]
                    )
                    self.assertEqual(r["eligible"], ref)
                    self.assertEqual(r["necessary"], ref - group[keep]["joint"])
                    self.assertLessEqual(r["isolated_cases"], r["necessary"])
                    self.assertLessEqual(r["isolated_seams"], r["different"])

    def test_matched_population(self):
        table = read("incident_rules_500")
        old = read("design_pool_500")
        families = read("incident_rules_family_500")
        for tag, n in (("total", 500), ("seen", 389), ("unseen", 111)):
            g = [r for r in table if r["support"] == tag]
            self.assertEqual({r["method"] for r in g}, ARMS)
            (ref,) = [r for r in old if r["support"] == tag and r["method"] == "direct"]
            for r in g:
                for k in r.keys() & ref.keys():
                    if k.startswith("raw_") or r["method"] == "direct":
                        self.assertEqual(r[k], ref[k])
                parts = [
                    f
                    for f in families
                    if f["support"] == tag and f["method"] == r["method"]
                ]
                self.assertEqual(sum(t["cases"] for t in parts), n)
                for k in set(parts[0]) - {"support", "n", "cases", "method", "subset"}:
                    self.assertEqual(sum(t[k] for t in parts), r[k])
                self.assertEqual(
                    r["valid"]
                    + r["generation_rejected"]
                    + r["solver_failed"]
                    + r["relation_rejected"],
                    n,
                )
                self.assertEqual(r["raw_over"] - r["fixed"] + r["harmed"], r["over"])

    def test_direction_counts(self):
        for r in read("incident_rules_500") + read("incident_rules_source_111"):
            self.assertEqual(r["right"] + r["reversed"] + r["missed"], r["targets"])
            self.assertEqual(r["right"] + r["reversed"] + r["extra"], r["proposed"])
            self.assertTrue(
                r["role_block"] + r["amount_block"] <= r["conflict"] <= r["possible"]
            )
            if "joint" in r:
                self.assertLessEqual(r["joint"] + r["isolated"], r["reference"])

    def test_paired_effects(self):
        table = {(r["support"], r["method"]): r for r in read("incident_rules_500")}
        for r in read("incident_rules_paired_500"):
            self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
            a, b = [table[r["support"], r[k]] for k in ("method", "control")]
            k = r["metric"]
            scale = 1 if k.endswith("_ppm") else 1e6 / r["n"]
            self.assertAlmostEqual((a[k] - b[k]) * scale, r["ppm"], delta=1.01)
            self.assertTrue(r["lo_ppm"] <= r["ppm"] <= r["hi_ppm"])
