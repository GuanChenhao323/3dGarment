"""Check normalized beams and paired graph comparisons without private examples."""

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
    d = {(r["support"], r["method"], r.get("policy", "")): r for r in data}
    if len(d) != n or len(data) != n:
        raise ValueError(name)
    return d


class UniquePrefix(unittest.TestCase):
    def test_pruning(self):
        old = table("opening_structure_500", 36)
        beam = table("opening_beam_500", 18)
        new = table("unique_prefix_500", 36)
        for k, r in new.items():
            tag, m, _ = k
            self.assertEqual(old[k]["paths"], r["old_paths"])
            self.assertEqual(beam[tag, m, ""]["unique"], r["old_unique"])
            self.assertLessEqual(r["old_unique"], r["old_sequences"])
            self.assertLessEqual(r["old_sequences"] + r["old_repeat"], r["old_paths"])
            self.assertEqual(r["old_unique"] + r["gained"] - r["lost"], r["unique"])
            self.assertLessEqual(r["valid"], r["unique"])
            self.assertLessEqual(r["unique"], r["paths"])
            self.assertLessEqual(r["paths"], 8 * r["valid"])
            self.assertLessEqual(r["exact"], new[tag, m, "any"]["exact"])
            if m == "canonical":
                self.assertEqual(r["same"], r["n"])
                self.assertEqual(r["gained"] + r["lost"], 0)
                for field, v in old[k].items():
                    if field != "same":
                        self.assertEqual(v, r[field])
        pairs = rows("unique_prefix_pairs")
        self.assertEqual(len(pairs), 252)
        for r in pairs:
            k = r["support"], r["method"], r["policy"]
            j = r["metric"]
            self.assertEqual(new[k][j] - old[k][j], r["higher"] - r["lower"])
            self.assertEqual(r["higher"] + r["lower"] + r["tied"], r["n"])
