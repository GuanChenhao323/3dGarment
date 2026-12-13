"""Offline consistency tests for the spatial ratio aggregate tables."""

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


class SpatialTables(TestCase):
    def test_generation(self):
        old = index(read("panel_vectors_500"))
        table = index(read("spatial_ratio_500"))
        select = index(read("spatial_ratio_select_500"))
        self.assertEqual((len(table), len(select)), (15, 27))
        for key, r in table.items():
            if key[1] == "late":
                self.assertEqual(old[key], r)
            self.assertEqual(select[key], r)
        for stem in ("spatial_ratio_", "spatial_ratio_select_"):
            full = index(read(stem + "500"))
            fam = read(stem + "family_500")
            for (tag, m), r in full.items():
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
                self.assertEqual(r["over"], r["raw_over"] - r["fixed"] + r["harmed"])
                sub = [x for x in fam if x["method"] == m and x["support"] == tag]
                self.assertEqual(sum(x["cases"] for x in sub), r["n"])
                for k in (
                    "verified",
                    "exact_verified",
                    "complete",
                    "t2",
                    "matched",
                    "over",
                ):
                    self.assertEqual(sum(x[k] for x in sub), r[k])
            for r in read(stem + "paired_500"):
                a, b = (full[r["support"], r[k]] for k in ("method", "control"))
                self.assertEqual(r["n"], r["higher"] + r["lower"] + r["tied"])
                k = r["metric"]
                self.assertAlmostEqual(
                    (a[k] - b[k]) * (1 if k.endswith("_ppm") else 1e6 / r["n"]),
                    r["ppm"],
                    delta=1.01,
                )

    def test_diagnostics(self):
        old = read("panel_vectors_rules_111")
        new = read("spatial_ratio_given_111")
        self.assertEqual(len(new), 33)
        for r in new:
            self.assertTrue(r["joint"] <= r["feasible"] <= r["valid"] <= r["cases"])
            self.assertLessEqual(r["clean"], r["feasible"])
            k = {
                "late": "pred",
                "roles": "roles",
                "given_modal": "modal",
                "declared": "declared",
            }.get(r["method"])
            if k:
                (v,) = [
                    x for x in old if x["subset"] == r["subset"] and x["method"] == k
                ]
                for c in set(r) - {"method"}:
                    self.assertEqual(v[c], r[c])

    def test_candidate_envelope(self):
        auto = read("spatial_ratio_requests_500")
        known = read("spatial_ratio_given_requests_111")
        for r in read("spatial_ratio_candidates"):
            self.assertTrue(
                r["per_design"]
                <= r["per_edge"]
                <= r["covered_roles"]
                <= r["recipients"]
            )
            self.assertTrue(
                r["best_one"] <= r["any_hits"] <= r["roles"] <= r["requests"]
            )
            a = r["scope"] == "auto"
            rows = auto if a else known
            prefix = "given_" if r["scope"] == "given" else ""
            eligible = [
                x
                for x in rows
                if x["support"] == ("total" if a else "unseen")
                and x["subset"] == "other"
                and x["method"]
                in (prefix + "common", prefix + "local", prefix + "modal")
            ]
            self.assertEqual(len(eligible), 3)
            for v in eligible:
                self.assertEqual(v["gathers"], r["requests"])
                self.assertEqual(v["correct"], r["roles"])
                self.assertLessEqual(v["hits"], r["best_one"])

    def test_requests_and_distributions(self):
        known = read("spatial_ratio_given_requests_111")
        laws = read("spatial_ratio_law_111")
        for t in laws:
            self.assertTrue(0 <= t["mass_ppm"] <= 1e6 and t["crps_um"] >= 0)
            if t["subset"] == "all" or t["method"] == "common_shift":
                continue
            m = "given_" + ("shift" if t["method"] == "local_shift" else t["method"])
            (r,) = [x for x in known if x["method"] == m and x["subset"] == t["subset"]]
            self.assertEqual(t["window_all"], r["all_hits"])
            self.assertEqual(t["window_hit"], r["hits"])
            self.assertEqual(t["requests"], r["correct"])
            self.assertAlmostEqual(
                t["window_um"], r["error_um"] / r["correct"], delta=0.501
            )
        for r in read("spatial_ratio_law_paired_111"):
            a, b = (
                next(
                    x
                    for x in laws
                    if x["method"] == r[q] and x["subset"] == r["subset"]
                )
                for q in ("method", "control")
            )
            k = r["metric"]
            self.assertAlmostEqual(
                (a[k] - b[k]) * (1e6 / a["requests"] if k.endswith("_hit") else 1),
                r["delta"],
                delta=1.01,
            )

    def test_cluster_bootstrap(self):
        known = read("spatial_ratio_given_requests_111")
        auto = read("spatial_ratio_requests_500")
        for r in read("spatial_ratio_candidates_paired"):
            pool = auto if r["scope"] == "auto" else known

            def get(m, pool=pool, r=r):
                if r["scope"] == "given":
                    m = "roles" if m == "original" else "given_" + m
                elif m == "original":
                    m = "late"
                (z,) = [
                    x
                    for x in pool
                    if x["method"] == m
                    and x["subset"] == "other"
                    and x["support"] in ("total", "unseen")
                    and x["n"] == r["n"]
                ]
                return z

            a, b = get(r["method"]), get(r["control"])
            k, scale = (
                ("hits", 1000000) if r["metric"] == "hit_ppm" else ("error_um", 1)
            )
            self.assertAlmostEqual(
                (a[k] - b[k]) * scale / a["correct"], r["delta"], delta=0.501
            )
