"""Validate the published aggregate tables offline, including matched denominators."""

import csv
import unittest
from pathlib import Path


def rows(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="utf8", newline=""
    ) as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def table(name, n):
    data = rows(name)
    index = {(r["support"], r["method"], r.get("policy", "")): r for r in data}
    if len(index) != n or len(data) != n:
        raise ValueError(name)
    return index


class OpeningTests(unittest.TestCase):
    def test_bits(self):
        old = table("live_address_prefix", 36)
        for k, r in table("opening_bits_500", 36).items():
            self.assertEqual(old[k]["closes"], r["openings"])
            self.assertEqual(old[k]["perfect"], r["exact_steps"])
            self.assertLessEqual(r["exact_steps"], r["exact_without_order"])
            for p in ("", "first_"):
                self.assertEqual(
                    sum(r[p + s] for s in ("both", "order", "flip")),
                    old[k][p + "attribute"],
                )

    def test_graphs(self):
        st = table("opening_structure_500", 36)
        orig = table("live_address_500", 36)
        unique = table("opening_beam_500", 18)
        for k, r in st.items():
            tag, m, _ = k
            if m == "plain":
                self.assertEqual(r, orig[k])
            u = unique[tag, m, ""]
            self.assertEqual(u["paths"], r["paths"])
            self.assertLessEqual(u["duplicates"], r["paths"] - u["unique"])
            self.assertLessEqual(r["valid"], u["unique"])
            self.assertLessEqual(r["exact"], st[tag, m, "any"]["exact"])
        for v in rows("opening_structure_pairs_500"):
            a, b = [
                st[v["support"], v[k], v["policy"]][v["metric"]]
                for k in ("method", "control")
            ]
            self.assertEqual(a - b, v["higher"] - v["lower"])
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])

    def test_geometry(self):
        cur = table("opening_geometry_500", 36)
        old = table("live_address_geometry", 72)
        for (tag, m, _), r in cur.items():
            self.assertEqual(
                sum(
                    r[k]
                    for k in (
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                        "valid",
                    )
                ),
                r["n"],
            )
            self.assertLessEqual(r["exact_verified"], r["verified"])
            self.assertLessEqual(r["verified"], r["complete"])
            if m == "plain":
                for k, v in r.items():
                    if k in old[tag, m, "late"]:
                        self.assertEqual(v, old[tag, m, "late"][k])
            if m == "swap":
                for k, v in r.items():
                    if k.startswith("raw_"):
                        self.assertEqual(v, cur[tag, "typed", ""][k])
        for v in rows("opening_geometry_pairs_500"):
            self.assertEqual(v["higher"] + v["lower"] + v["tied"], v["n"])
            if v["metric"] in ("verified", "exact_verified", "complete", "t2"):
                a, b = [
                    cur[v["support"], v[k], ""][v["metric"]]
                    for k in ("method", "control")
                ]
                self.assertEqual(a - b, v["higher"] - v["lower"])

    def test_types(self):
        cur = table("opening_geometry_500", 36)
        audit = table("opening_gather_500", 12)
        for (tag, m, _), v in audit.items():
            self.assertEqual(v["matched"], cur[tag, m, ""]["raw_matched"])
            self.assertEqual(v["predicted"], v["tp"] + v["fp"] + v["unmatched_called"])
            self.assertLessEqual(v["donor"], v["tp"])
            baseline = audit[tag, "typed", ""]
            self.assertEqual(v["tp"] + v["fn"], baseline["tp"] + baseline["fn"])
