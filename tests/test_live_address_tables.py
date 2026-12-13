"""Offline consistency tests for the live-address aggregate tables."""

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


def lookup(name):
    rows = read(name)
    table = {(v["support"], v["method"], v["policy"]): v for v in rows}
    if len(rows) != len(table):
        raise ValueError("Duplicates")
    return table


class LiveAddressTables(TestCase):
    def test_beam(self):
        old = index(read("part_aux_500"))
        table = lookup("live_address_500")
        self.assertEqual(len(table), 36)
        for (tag, m, p), v in table.items():
            if m == "plain" and (tag, p + "_plain") in old:
                for k, x in old[tag, p + "_plain"].items():
                    if k != "method":
                        self.assertEqual(v[k], x)
            if p == "mean":
                upper = table[tag, m, "any"]
                self.assertEqual(v["valid"], upper["valid"])
                for k in ("degrees", "rings", "oriented", "exact", "both", "incidence"):
                    self.assertLessEqual(v[k], upper[k])
            self.assertLessEqual(v["exact"], min(v["oriented"], v["rings"]))
            self.assertLessEqual(v["paths"], 8 * v["valid"])
        for v in read("live_address_pairs"):
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])
            a, b = (
                table[v["support"], v[k], v["policy"]] for k in ("method", "control")
            )
            self.assertEqual(v["higher"] - v["lower"], a[v["metric"]] - b[v["metric"]])

    def test_true_history(self):
        rows = lookup("live_address_prefix")
        self.assertEqual(len(rows), 36)
        for (tag, _, _), r in rows.items():
            keys = ("free", "delimiter", "direction", "attribute", "pointer")
            self.assertEqual(sum(r[k] for k in keys), r["errors"])
            self.assertEqual(sum(r["first_" + k] for k in keys) + r["perfect"], r["n"])
            self.assertLessEqual(r["outside8"], r["outside2"])
            self.assertLessEqual(r["pointer_only"], r["first_pointer"])
            self.assertEqual(rows[tag, "plain", "aligned"]["actions"], r["actions"])

    def test_render(self):
        rows = lookup("live_address_geometry")
        self.assertEqual(len(rows), 72)
        base = index(read("panel_vectors_500"))
        topology = lookup("live_address_500")
        for (tag, m, p), v in rows.items():
            if m == "plain" and (tag, p) in base:
                for k, x in base[tag, p].items():
                    if k != "method":
                        self.assertEqual(v[k], x)
            self.assertEqual(v["oriented"], topology[tag, m, "mean"]["oriented"])
            self.assertLessEqual(v["oriented_verified"], v["oriented_complete"])
            self.assertLessEqual(v["oriented_complete"], v["complete"])
            self.assertLessEqual(v["exact_verified"], v["oriented_verified"])
            self.assertEqual(
                sum(
                    v[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "solver_failed",
                        "relation_rejected",
                    )
                ),
                v["n"],
            )
            self.assertEqual(v["raw_over"] - v["fixed"] + v["harmed"], v["over"])
            for k in v:
                if k.startswith("raw_"):
                    self.assertEqual(v[k], rows[tag, m, p.split("_")[0]][k])
        for v in read("live_address_geometry_pairs"):
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])
            a, b = (
                rows[(v["support"], *v[k].split("_", 1))] for k in ("method", "control")
            )
            if v["metric"] in ("complete", "verified", "t2", "exact_verified"):
                self.assertEqual(
                    v["higher"] - v["lower"], a[v["metric"]] - b[v["metric"]]
                )

    def test_family_control(self):
        old = lookup("live_address_500")
        table = lookup("action_family_500")
        self.assertEqual(len(table), 24)
        for k, v in table.items():
            if k[1] == "plain":
                self.assertEqual(v, old[k])
            for item in ("valid", "degrees", "oriented", "exact", "both", "stitches"):
                self.assertLessEqual(v[item], table[k[0], k[1], "any"][item])
        for r in read("action_family_pairs"):
            a, b = (
                table[r["support"], r[k], r["policy"]] for k in ("method", "control")
            )
            self.assertEqual(a[r["metric"]] - b[r["metric"]], r["higher"] - r["lower"])
            self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])

    def test_combined_audit(self):
        base = lookup("live_address_geometry")
        family = lookup("action_family_geometry")
        self.assertEqual(len(family), 48)
        for k, v in family.items():
            if k[1] == "plain":
                self.assertEqual(v, base[k])
            self.assertEqual(
                v["valid"]
                + v["generation_rejected"]
                + v["relation_rejected"]
                + v["solver_failed"],
                v["n"],
            )
            self.assertLessEqual(v["exact_verified"], v["oriented_verified"])
        base.update(family)
        for r in read("action_family_geometry_pairs"):
            self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
            if r["metric"] in ("complete", "t2", "verified", "exact_verified"):
                a, b = (
                    base[(r["support"], *r[k].split("_", 1))]
                    for k in ("method", "control")
                )
                self.assertEqual(
                    a[r["metric"]] - b[r["metric"]], r["higher"] - r["lower"]
                )
        rows = read("live_address_populations")
        table = {(r["subset"], r["method"], r["policy"]): r for r in rows}
        self.assertEqual(len(table), 64)
        for (s, m, p), r in table.items():
            self.assertEqual(
                r["verified"] - table[s, m, "free_eq"]["verified"],
                r["gains"] - r["losses"],
            )
            self.assertLessEqual(r["median_um"], r["max_um"])
            if s == "all":
                ref = base["total", m, p]
                self.assertEqual(r["mean_um"], ref["cd_um"])
                for k in (
                    "verified",
                    "exact_verified",
                    "t2",
                    "valid",
                    "complete",
                    "t1_fail",
                ):
                    self.assertEqual(
                        sum(table[q, m, p][k] for q in ("ordinary", "modal", "other")),
                        r[k],
                    )
                    self.assertEqual(ref[k], r[k])
