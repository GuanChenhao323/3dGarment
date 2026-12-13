"""Reconcile the distributed aggregates without the research data or model weights."""

import csv
from pathlib import Path
from unittest import TestCase

from plot_part_aux import results

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SUPPORT = {"total": 500, "seen": 389, "unseen": 111}


def rows(name):
    with (REPORTS / f"part_{name}_500.csv").open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def index(name, keys):
    table = rows(name)
    data = {tuple(r[k] for k in keys): r for r in table}
    if len(data) != len(table):
        raise ValueError("Duplicate summary row")
    return data


class PartTables(TestCase):
    def test_projections(self):
        series = results(REPORTS)
        self.assertEqual(len(series), 10)
        verify = index("verify", ("support", "method", "policy"))
        raw = index("raw", ("support", "method"))
        role = index("role", ("support", "method", "policy"))
        aux = index("aux", ("support", "method"))
        for s, n in SUPPORT.items():
            for m in ("plain", "both"):
                before = raw[s, m]
                generation = aux[s, "mean_" + m]
                self.assertEqual(before["valid"], generation["valid"])
                for p in ("equal", "program_fixed", "independent"):
                    after = verify[s, m, p]
                    self.assertEqual(int(after["n"]), n)
                    self.assertEqual(after["exact"], generation["exact"])
                    for k in (
                        "valid",
                        "over",
                        "matched",
                        "complete",
                        "iou_ppm",
                        "f1_ppm",
                        "cut_fail",
                        "clean",
                    ):
                        self.assertEqual(before[k], after["raw_" + k])
                    self.assertEqual(
                        int(before["over"])
                        - int(after["fixed"])
                        + int(after["harmed"]),
                        int(after["over"]),
                    )
                    self.assertEqual(
                        sum(
                            int(after[k])
                            for k in (
                                "valid",
                                "generation_rejected",
                                "relation_rejected",
                                "solver_failed",
                            )
                        ),
                        n,
                    )
                    if p == "program_fixed":
                        repeat = role[s, m, "declared"]
                        for key in set(after) & set(repeat) - {"policy"}:
                            self.assertEqual(after[key], repeat[key])

    def test_partitions(self):
        verify = index("verify", ("support", "method", "policy"))
        for name in ("verify_family", "verify_transition"):
            table = rows(name)
            for (s, m, p), v in verify.items():
                if m == "original":
                    continue
                group = [
                    r
                    for r in table
                    if (r["support"], r["method"], r["policy"]) == (s, m, p)
                ]
                self.assertEqual(len(group), len({r["subset"] for r in group}))
                self.assertEqual(sum(int(r["cases"]) for r in group), SUPPORT[s])
                for key in (
                    "matched",
                    "complete",
                    "fixed",
                    "harmed",
                    "over",
                    "valid",
                    "t2",
                    "verified",
                    "exact_verified",
                    "iou_ppm",
                    "f1_ppm",
                ):
                    value = sum(int(r[key]) for r in group)
                    if key.endswith("_ppm"):
                        value = round(value / SUPPORT[s])
                    self.assertEqual(value, int(v[key]))

    def test_pairs(self):
        verify = index("verify", ("support", "method", "policy"))
        raw = index("raw", ("support", "method"))
        role = index("role", ("support", "method", "policy"))
        aux = index("aux", ("support", "method"))
        for name in ("verify", "raw", "role", "aux"):
            for r in rows(name + "_paired"):
                s, a, b, k = r["support"], r["method"], r["control"], r["metric"]
                n = int(r["n"])
                self.assertEqual(
                    sum(int(r[key]) for key in ("higher", "lower", "tied")), n
                )
                if name == "aux":
                    x, y = aux[s, a], aux[s, b]
                elif name == "role":
                    x, y = role[s, r["policy"], a], role[s, r["policy"], b]
                elif name == "raw":
                    x, y = verify[s, a, r["policy"]], raw[s, a]
                else:
                    x, y = verify[s, a, r["rule"]], verify[s, b, r["baseline"]]
                if k in ("iou_ppm", "f1_ppm"):
                    self.assertLessEqual(abs(int(x[k]) - int(y[k]) - int(r["ppm"])), 1)
                else:
                    diff = int(x[k]) - int(y[k])
                    self.assertLessEqual(abs(diff * 1e6 / n - int(r["ppm"])), 0.51)
                    if k not in ("over", "fixed", "harmed"):
                        self.assertEqual(diff, int(r["higher"]) - int(r["lower"]))
