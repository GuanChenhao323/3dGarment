"""Offline consistency tests for the eight panel vector aggregate tables."""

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


class PanelVectorTables(TestCase):
    def test_direct_and_family_totals(self):
        table = index(read("panel_vectors_500"))
        self.assertEqual(len(table), 24)
        prior = index(read("design_pool_500"))
        families = read("panel_vectors_family_500")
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
        table = index(read("panel_vectors_500"))
        for r in read("panel_vectors_internal_500"):
            old = table[r["support"], r["method"]]
            self.assertEqual(r["draft_bad"] - r["toward"] + r["away"], r["closed_bad"])
            self.assertEqual(
                r["ref_before"] - r["ref_fixed"] + r["ref_harmed"], r["ref_after"]
            )
            self.assertEqual(r["ref_after"], old["raw_over"])
            self.assertEqual(r["valid"], old["raw_valid"])
            self.assertEqual(r["matched"], old["raw_matched"])

            if r["method"] != "free":
                self.assertEqual(r["goals_bad"], 0)

    def test_paired(self):
        for given in (False, True):
            stem = "panel_vectors_given_" if given else "panel_vectors_"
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

    def test_bounds(self):
        table = {
            (r["subset"], r["method"]): r
            for r in read("panel_vectors_given_111")
            if r["support"] == "unseen"
        }
        for r in table.values():
            self.assertEqual(r["valid"], r["blocked"] + r["coupled"] + r["feasible"])
            self.assertLessEqual(r["joint"], r["feasible"])
            self.assertLessEqual(r["feasible"] + r["blocked10"], r["valid"])
            self.assertLessEqual(r["blocked20"], r["blocked10"])
            self.assertLessEqual(r["pairs20"], r["pairs10"])
            self.assertLessEqual(r["pairs10"], r["straight"])
            self.assertLessEqual(r["blocked10"], r["pairs10"])

    def test_motion(self):
        internal = index(read("panel_vectors_internal_500"))
        motion = index(read("panel_vectors_motion_500"))
        self.assertEqual(set(internal), set(motion))
        for key, row in motion.items():
            src = internal[key]
            self.assertEqual(src["valid"], row["valid"])
            self.assertEqual(src["shift_um"], row["shift_um"])
            self.assertTrue(0 <= row["over20"] <= row["over10"] <= row["valid"])
            self.assertTrue(
                0 <= row["median_um"] <= row["p90_um"] <= src["max_shift_um"]
            )
            self.assertTrue(0 <= row["reversed"] <= row["flips"] <= row["panels"])
            self.assertGreaterEqual(row["edges"], 3 * row["panels"])
            if row["method"] == "late":
                for k in ("edges", "panels", "open_um"):
                    self.assertEqual(row[k], motion[key[0], "free"][k])

    def test_substitutions(self):
        old = read("panel_vectors_given_111")
        rows = read("panel_vectors_rules_111")
        self.assertEqual(len(rows), 15)
        for part in ("all", "other", "remaining"):
            d = {r["method"]: r for r in rows if r["subset"] == part}
            self.assertEqual(len(d), 5)
            for m, r in d.items():
                self.assertEqual(
                    r["cases"], {"all": 111, "other": 93, "remaining": 18}[part]
                )
                self.assertLessEqual(r["clean"], r["feasible"])
                self.assertLessEqual(r["joint"], r["feasible"])
                for b in ("pred", "declared"):
                    for k in ("feasible", "joint"):
                        self.assertEqual(
                            r[k] - d[b][k],
                            r[b + "_" + k + "_gain"] - r[b + "_" + k + "_loss"],
                        )
                if m in ("pred", "declared") and part != "remaining":
                    arm = "late" if m == "pred" else m
                    (base,) = [
                        z
                        for z in old
                        if z["support"] == "unseen"
                        and z["method"] == arm
                        and z["subset"] == part
                    ]
                    for k in (
                        "cases",
                        "seams",
                        "over",
                        "clean",
                        "feasible",
                        "cut_fail",
                    ):
                        self.assertEqual(r[k], base[k])
        for m in {r["method"] for r in rows}:
            group = {r["subset"]: r for r in rows if r["method"] == m}
            for k, v in group["all"].items():
                if k not in ("support", "subset", "method", "n"):
                    self.assertEqual(v, group["other"][k] + group["remaining"][k])
