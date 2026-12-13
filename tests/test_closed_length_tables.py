"""Offline consistency tests for the eight shared-vertex aggregate tables."""

import csv
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def index(rows):
    d = {
        (r["support"], r["method"]): r for r in rows if r.get("subset", "all") == "all"
    }
    if len(d) != sum(r.get("subset", "all") == "all" for r in rows):
        raise ValueError("Duplicate")
    return d


class ClosedLengthTables(TestCase):
    def test_direct_and_family_totals(self):
        table = index(read("closed_lengths_500"))
        self.assertEqual(len(table), 24)
        prior = index(read("design_pool_500"))
        families = read("closed_lengths_family_500")
        for (tag, m), r in table.items():
            self.assertEqual(r["n"], {"total": 500, "unseen": 111, "seen": 389}[tag])
            if m == "direct":
                old = prior[tag, m]
                for k, v in r.items():
                    self.assertEqual(old[k], v, k)
            if m.endswith("_eq"):
                for k in r:
                    if k.startswith("raw_"):
                        self.assertEqual(r[k], table[tag, m[:-3]][k])
            self.assertEqual(
                r["n"],
                sum(
                    r[k]
                    for k in (
                        "valid",
                        "solver_failed",
                        "generation_rejected",
                        "relation_rejected",
                    )
                ),
            )
            self.assertEqual(r["raw_over"] - r["fixed"] + r["harmed"], r["over"])
            group = [t for t in families if t["method"] == m and t["support"] == tag]
            self.assertEqual(sum(t["cases"] for t in group), r["n"])
            for k in set(group[0]) - {"cases", "n", "support", "subset", "method"}:
                self.assertEqual(sum(t[k] for t in group), r[k], k)

    def test_internal(self):
        table = index(read("closed_lengths_500"))
        for r in read("closed_lengths_internal_500"):
            old = table[r["support"], r["method"]]
            self.assertEqual(r["draft_bad"] - r["toward"] + r["away"], r["closed_bad"])
            self.assertEqual(
                r["ref_before"] - r["ref_fixed"] + r["ref_harmed"], r["ref_after"]
            )
            self.assertEqual(r["ref_after"], old["raw_over"])
            self.assertEqual(r["valid"], old["raw_valid"])
            self.assertEqual(r["matched"], old["raw_matched"])
            self.assertLessEqual(r["max_shift_um"], 10001)
            if r["method"] != "free":
                self.assertEqual(r["goals_bad"], 0)

    def test_paired(self):
        for given in (False, True):
            stem = "closed_lengths_given_" if given else "closed_lengths_"
            n = "111" if given else "500"
            table = index(read(stem + n))
            for r in read(stem + "paired_" + n):
                a, b = [table[r["support"], r[m]] for m in ("method", "control")]
                self.assertEqual(sum(r[k] for k in ("higher", "lower", "tied")), r["n"])
                self.assertEqual(r["n"], a["n"])
                k = r["metric"]
                scale = (
                    1
                    if k.endswith("_ppm")
                    else 1000
                    if k == "worst_um"
                    else 1e6 / r["n"]
                )
                self.assertAlmostEqual(
                    (a[k] - b[k]) * scale,
                    r["ppm"],
                    delta=1000 if k == "worst_um" else 1.01,
                )
                self.assertTrue(r["lo_ppm"] <= r["ppm"] <= r["hi_ppm"])

    def test_bounds_and_steps(self):
        table = {
            (r["subset"], r["method"]): r
            for r in read("closed_lengths_given_111")
            if r["support"] == "unseen"
        }
        for r in table.values():
            self.assertEqual(r["valid"], r["blocked"] + r["coupled"] + r["feasible"])
            self.assertLessEqual(r["joint"], r["feasible"])
        for r in read("closed_lengths_bound_111"):
            for k in ("cases", "seams"):
                seq = [r[f"{k}_{b}"] for b in (10, 20, 30, 40)]
                self.assertEqual(seq, sorted(seq, reverse=True))
            self.assertEqual(
                r["seams_20"], sum(r[k] for k in ("gather", "seam_equal", "ease"))
            )
            self.assertLessEqual(
                max(r["pred_feasible"], r["oracle_feasible"]) + r["cases_20"],
                r["cases"],
            )
        for r in read("closed_lengths_step_111"):
            old = table[r["subset"], r["method"]]
            self.assertEqual(r["feasible"], old["feasible"] + r["gain"] - r["loss"])
            self.assertEqual(r["cases"], r["gain"] + r["loss"] + r["tie"])
            if r["policy"] == "trained":
                for k in ("joint", "feasible", "over"):
                    self.assertEqual(r[k], old[k])
