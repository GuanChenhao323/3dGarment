"""Cross-check the released tables without reading any individual designs."""

import csv
from unittest import TestCase

from plot_design_pool import ROOT, results, rows, selection

REPORT = ROOT / "reports"
GROUPS = {"total": 500, "seen": 389, "unseen": 111}


def blind():
    return rows(REPORT, "500") + rows(REPORT, "scale_500")


class DesignPoolTables(TestCase):
    def test_projection_and_subset_accounting(self):
        results(REPORT)
        items = blind()
        families = rows(REPORT, "family_500") + [
            r for r in items if r.get("subset", "all") != "all"
        ]
        for tag, n in GROUPS.items():
            for m, r in selection(items, tag, n).items():
                with self.subTest(support=tag, method=m):
                    self.assertEqual(
                        n,
                        int(r["valid"])
                        + int(r["generation_rejected"])
                        + int(r["relation_rejected"])
                        + int(r["solver_failed"]),
                    )
                    self.assertEqual(
                        int(r["raw_over"]) - int(r["fixed"]) + int(r["harmed"]),
                        int(r["over"]),
                    )
                    self.assertTrue(
                        int(r["verified"])
                        <= int(r["reference"])
                        <= int(r["raw_complete"])
                        <= int(r["valid"])
                    )
                    parts = [
                        s for s in families if s["support"] == tag and s["method"] == m
                    ]
                    self.assertEqual(len(parts), len({s["subset"] for s in parts}))
                    self.assertEqual(n, sum(int(s["cases"]) for s in parts))
                    for key in (
                        "valid",
                        "complete",
                        "reference",
                        "verified",
                        "exact_verified",
                        "t2",
                        "matched",
                        "over",
                        "fixed",
                        "harmed",
                    ):
                        self.assertEqual(
                            int(r[key]), sum(int(s[key]) for s in parts), key
                        )

    def test_control_reproduced(self):
        with (REPORT / "part_verify_500.csv").open(encoding="utf8", newline="") as f:
            prior = [
                r
                for r in csv.DictReader(f)
                if r["method"] == "plain" and r["policy"] == "independent"
            ]
        for tag, n in GROUPS.items():
            current = selection(blind(), tag, n)["direct"]
            (old,) = [r for r in prior if r["support"] == tag]
            shared = set(old) & set(current) - {"method"}
            self.assertGreaterEqual(len(shared), 25)
            for key in shared:
                self.assertEqual(current[key], old[key], key)

    def test_given_addresses(self):
        for r in rows(REPORT, "given_111"):
            self.assertEqual(
                sum(int(r[k]) for k in ("blocked", "coupled", "feasible")),
                int(r["valid"]),
            )
            self.assertTrue(
                int(r["joint"])
                <= int(r["feasible"])
                <= int(r["valid"])
                <= int(r["cases"])
            )
            self.assertLessEqual(int(r["over"]), int(r["seams"]))

    def test_pairing_and_units(self):
        for file in ("paired_500", "scale_paired_500", "given_paired_111"):
            src = rows(REPORT, "given_111") if file.startswith("given") else blind()
            for r in rows(REPORT, file):
                n = int(r["n"])
                self.assertEqual(n, {**GROUPS, "new_order": 62}[r["support"]])
                self.assertEqual(n, sum(int(r[k]) for k in ("higher", "lower", "tied")))
                ref = selection(src, r["support"], n)
                k = r["metric"]
                diff = int(ref[r["method"]][k]) - int(ref[r["control"]][k])
                scale = (
                    1 if k.endswith("_ppm") else 1000 if k == "worst_um" else 1e6 / n
                )
                self.assertAlmostEqual(
                    diff * scale,
                    int(r["ppm"]),
                    delta=scale if k == "worst_um" else 1.01,
                    msg=str(r),
                )
                self.assertTrue(int(r["lo_ppm"]) <= int(r["ppm"]) <= int(r["hi_ppm"]))
