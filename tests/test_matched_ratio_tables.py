"""Offline consistency tests for the matched intervention aggregate tables."""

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


class MatchedTests(TestCase):
    def test_coverage(self):
        base = index(read("spatial_ratio_500"))
        rows = index(read("matched_ratios_500"))
        cover = read("matched_ratios_coverage")
        for (tag, m), r in rows.items():
            if m == "late":
                self.assertEqual(r, base[tag, m])
            if m == "solver":
                for k in r:
                    if k.startswith("raw_"):
                        self.assertEqual(r[k], base[tag, "late"][k])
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
            for scope in ("coverage", "population"):
                a = [
                    v
                    for v in cover
                    if (v["support"], v["method"], v["scope"]) == (tag, m, scope)
                ]
                self.assertEqual(sum(x["cases"] for x in a), r["n"])
                for k in (
                    "over",
                    "valid",
                    "complete",
                    "directed",
                    "t2",
                    "verified",
                    "exact_verified",
                    "t1_fail",
                ):
                    self.assertEqual(sum(x[k] for x in a), r[k])
                self.assertEqual(
                    sum(x["gains"] - x["losses"] for x in a),
                    r["verified"] - base[tag, "late"]["verified"],
                )
                for v in a:
                    self.assertEqual(
                        v["gathers"], v["eligible"] + v["missing"] + v["reversed"]
                    )
                    self.assertEqual(
                        v["anchor_after"],
                        v["anchor_before"] - v["removed"] + v["introduced"],
                    )
                    self.assertLessEqual(v["stable_gains"], v["gains"])
                    if m in ("solver", "late"):
                        self.assertEqual(v["changed_map"], 0)
        for v in read("matched_ratios_pairs"):
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])
            if v["metric"] in ("verified", "exact_verified", "t2", "complete"):
                self.assertEqual(
                    v["higher"] - v["lower"],
                    rows[v["support"], v["method"]][v["metric"]]
                    - rows[v["support"], v["control"]][v["metric"]],
                )

    def test_spans(self):
        rows = read("paired_subdivisions_500")
        for v in rows:
            self.assertEqual(v["both"], v["free"] + v["new"])
            self.assertLessEqual(v["count_only"], v["new"])
            self.assertLessEqual(v["exact"], min(v["free"], v["paired"]))
            self.assertLessEqual(v["paired"], v["both"])
            self.assertLessEqual(v["both"], v["valid"])
            self.assertLessEqual(v["mixed"], v["multiple"])
            self.assertEqual(v["seams"] - v["spans"], v["multi_edges"] - v["multiple"])
            if v["subset"] == "all":
                for k in set(v) - {"n", "subset", "support"}:
                    self.assertEqual(
                        v[k],
                        sum(
                            x[k]
                            for x in rows
                            if x["subset"] != "all" and x["support"] == v["support"]
                        ),
                    )
