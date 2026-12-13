"""Validate published selection contrasts and the source of fallback gains."""

import unittest

from tests.test_completed_tables import rows


class FragmentTables(unittest.TestCase):
    def test_depth(self):
        for r in rows("panel_splice_depth"):
            sizes = [r[f"depth_{k}"] for k in (8, 32, 64, 128, 256, 512, 1024)]
            chain = [
                r["retained"],
                *sizes[1:],
                r["distinct"],
                r["inside"],
                r["two"],
                r["eligible"],
            ]
            self.assertLessEqual(sizes[0], sizes[1])
            self.assertEqual(chain, sorted(chain))
        d = rows("fragment_vote_topology")
        self.assertEqual(len(d), 168)
        for r in d:
            self.assertLessEqual(r["exact"], r["oriented"])
            self.assertLessEqual(r["oriented"], r["valid"])
            self.assertLessEqual(r["valid"], r["eligible"])

    def test_pairs(self):
        d = rows("fragment_selection")
        self.assertEqual(len(d), 42)
        groups = {(r["support"], r["method"]): r for r in d if r["subset"] == "all"}
        pairs = rows("fragment_selection_pairs")
        self.assertEqual(len(pairs), 216)
        for p in pairs:
            a, b = [groups[p["support"], p[k]] for k in ("method", "control")]
            j = p["metric"]
            self.assertEqual(p["n"], p["higher"] + p["lower"] + p["tied"])
            self.assertEqual(a["eligible"], p["n"])
            if j.endswith("_ppm"):
                self.assertLessEqual(abs(a[j] - b[j] - p["ppm"]), 1)
            else:
                self.assertEqual(a[j] - b[j], p["higher"] - p["lower"])
        for r in d:
            if r["subset"] == "novel":
                self.assertEqual((r["eligible"], r["complete"]), (54, 0))

    def test_empty(self):
        d = rows("empty_beam_controls")
        self.assertEqual(len(d), 21)
        groups = {(r["method"], r["subset"]): r for r in d}
        for k in {r["method"] for r in d}:
            a, b, t = [groups[k, j] for j in ("empty", "nonempty", "total")]
            self.assertEqual(
                (a["eligible"], b["eligible"], t["eligible"]), (15, 485, 500)
            )
            for j in ("valid", "complete", "verified", "matched", "over", "t2"):
                self.assertEqual(a[j] + b[j], t[j])
                if k != "merged":
                    self.assertEqual(b[j], groups["reject", "nonempty"][j])
            for j in ("iou_ppm", "f1_ppm"):
                self.assertLessEqual(abs(15 * a[j] + 485 * b[j] - 500 * t[j]), 500)
            self.assertEqual((a["complete"], t["gain"], t["loss"]), (0, 0, 0))
