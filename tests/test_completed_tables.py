"""Verify denominators and paired differences entirely from public tables."""

import csv
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def table(name, n):
    data = rows(name)
    d = {
        (r["support"], r["method"], r.get("policy", r.get("rule", ""))): r for r in data
    }
    if len(d) != n or len(data) != n:
        raise ValueError(name)
    return d


def exact(x, y):
    n = x + y
    return min(1, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2**n)


class Completed(unittest.TestCase):
    def test_structure(self):
        old = table("opening_structure_500", 36)
        new = table("completed_structure_500", 24)
        for key, r in new.items():
            tag, m, _ = key
            if m == "plain":
                self.assertEqual(r, old[key])
            self.assertLessEqual(r["exact"], new[tag, m, "any"]["exact"])
            self.assertLessEqual(r["exact"], r["oriented"])
        for r in rows("completed_structure_pairs"):
            a, b = [new[r["support"], r[k], r["policy"]] for k in ("method", "control")]
            self.assertEqual(r["higher"] - r["lower"], a[r["metric"]] - b[r["metric"]])

    def test_scores(self):
        scores = table("completed_geometry_500", 60)
        extra = table("completed_endpoint_500", 24)
        diag = table("completed_diagnostic_500", 36)
        original = table("live_address_geometry", 72)
        self.assertFalse(scores.keys() & extra.keys())
        scores.update(extra)
        for (tag, m, _), r in scores.items():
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
            self.assertLessEqual(r["verified"], r["strict"])
            self.assertLessEqual(r["strict"], min(r["complete"], r["t2"]))
            if m in ("old_free", "old_late", "plain_equal"):
                ref = original[
                    tag,
                    "plain",
                    {"old_free": "free", "old_late": "late", "plain_equal": "free_eq"}[
                        m
                    ],
                ]
                for k, v in r.items():
                    if k in ref and k != "method":
                        self.assertEqual(v, ref[k])
            if m.endswith(("_equal", "_fixed", "_pred")):
                raw = scores[tag, m.split("_")[0] + "_raw", ""]
                for k in ("matched", "complete", "valid", "over", "f1_ppm", "iou_ppm"):
                    self.assertEqual(r["raw_" + k], raw[k])
            if m.endswith(("_full", "_raw")):
                a, p = m.split("_")
                d = diag[tag, a, p]
                self.assertEqual(d["eligible"], scores[tag, a + "_raw", ""]["complete"])
                self.assertEqual(r["verified"], d["verified"])
        for name, n in (("geometry", 416), ("endpoint", 96), ("same_draft", 144)):
            tests = rows("completed_" + name + "_pairs")
            self.assertEqual(len(tests), n)
            for r in tests:
                self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
                if r["metric"] in (
                    "t2",
                    "verified",
                    "strict",
                    "complete",
                    "exact_verified",
                    "t1_fail",
                ):
                    a, b = [
                        scores[r["support"], r[k], ""][r["metric"]]
                        for k in ("method", "control")
                    ]
                    self.assertEqual(r["higher"] - r["lower"], a - b)

    def test_calls(self):
        old = table("completed_readout_500", 24)
        for (tag, m, k), v in table("completed_calls_500", 24).items():
            self.assertEqual(v["tp"] + v["fn"], v["ref"])
            self.assertEqual(v["tp"] + v["fp"] + v["unmatched_calls"], v["called"])
            self.assertLessEqual(v["directed"], v["tp"])
            if k == "gather":
                for field in ("tp", "fp", "fn", "matched"):
                    self.assertEqual(old[tag, m, "pred"][field], v[field])

    def test_discordant_ease(self):
        data = rows("completed_ease_replay")
        self.assertEqual(len(data), 20)
        tests = rows("completed_same_draft_pairs")
        for m in ("plain", "joint"):
            (v,) = [
                q
                for q in tests
                if q["support"] == "total"
                and q["method"] == m + "_full"
                and q["control"] == m + "_pred"
                and q["metric"] == "verified"
            ]
            for subset, n in (("gain", v["higher"]), ("loss", v["lower"])):
                d = {
                    r["policy"]: r
                    for r in data
                    if r["method"] == m and r["subset"] == subset
                }
                self.assertEqual(len(d), 5)
                self.assertTrue(all(r["cases"] == n for r in d.values()))
                self.assertEqual(
                    d["predicted"]["verified"], n if subset == "gain" else 0
                )
                self.assertEqual(
                    d["plain_ease"]["verified"], 0 if subset == "gain" else n
                )
                self.assertEqual(d["limit"]["verified"], n)

    def test_endpoints(self):
        native = table("completed_native_500", 60)
        counts = table("completed_verification_500", 60)
        diag = table("completed_diagnostic_500", 36)
        for (tag, m, _), v in native.items():
            a, p = m.split("_")
            r = counts[tag, a, p]
            self.assertEqual(
                v["native"] - v["native_only"] + v["reference_only"], v["independent"]
            )
            self.assertEqual(v["independent"], r["t2"])
            self.assertEqual(v["independent"] - v["partial"], r["strict"])
            self.assertEqual(v["verified"], r["verified"])
            self.assertEqual(
                r["verified"] + r["oracle_only"] - r["method_only"],
                diag[tag, a, "oracle"]["verified"],
            )
            self.assertLessEqual(v["native_spr"], v["native"])
        pairs = rows("completed_native_pairs")
        self.assertEqual(len(pairs), 108)
        for r in pairs:
            x, y = r["higher"], r["lower"]
            self.assertEqual(x + y + r["tied"], r["n"])
            a, b = [
                native[r["support"], r[k], ""][r["metric"]]
                for k in ("method", "control")
            ]
            self.assertEqual(x - y, a - b)
            self.assertTrue(
                math.isclose(
                    exact(x, y),
                    r["p_significand"] * 10.0 ** r["p_exponent"],
                    rel_tol=1e-7,
                )
            )
