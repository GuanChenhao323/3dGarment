"""Reconcile graph retrieval, ordered splices and downstream diagnostic cohorts."""

import unittest

from tests.test_completed_tables import rows, table


def data(name, *fields):
    entries = rows("panel_splice_" + name)
    result = {tuple(v[k] for k in ("support", "subset", *fields)): v for v in entries}
    assert len(entries) == len(result)
    return result


class Tables(unittest.TestCase):
    def test_access(self):
        a = data("access")
        t = data("topology", "method", "policy")
        old = table("guided_structure", 48)
        self.assertEqual((len(t), len(a)), (77, 7))
        for (tag, sub, m, k), v in t.items():
            p = a[tag, sub]
            self.assertEqual(v["eligible"], p["eligible"])
            self.assertEqual(p["paths"], 64 * p["eligible"])
            self.assertLessEqual(p["serial"], p["joined"])
            self.assertLessEqual(p["joined"], min(p["prefix"], p["suffix"]))
            for j in ("exact", "oriented"):
                self.assertLessEqual(v["extra_" + j], v[j])
                self.assertLessEqual(v[j], t[tag, sub, m, "any"][j])
                if m in ("ranked", "splice"):
                    self.assertLessEqual(v[j], t[tag, sub, "pool", "any"][j])
            self.assertLessEqual(v["exact"], v["oriented"])
            self.assertLessEqual(v["oriented"], v["both"])
            self.assertLessEqual(v["both"], v["stitches"])
            if sub == "all" and m in ("plain", "open"):
                for field in ("valid", "stitches", "both", "exact", "oriented"):
                    self.assertEqual(v[field], old[tag, m, k][field])
        for r in rows("panel_splice_support"):
            self.assertEqual(
                r["eligible"], sum(r[k] for k in ("seen", "two", "more", "unreachable"))
            )
            self.assertLessEqual(r["either"] + r["beam"], r["eligible"])
            self.assertLessEqual(r["beam_splice"], r["either"])

    def test_traces(self):
        t = data("topology", "method", "policy")
        results = data("geometry", "method", "budget")
        self.assertEqual(len(results), 28)
        for (tag, sub, m, b), v in results.items():
            a = t[tag, sub, "pool" if b == 64 else "ranked", "any"]
            w = results[tag, sub, "separate", b]
            self.assertEqual(w["selected"], a["exact"])
            self.assertEqual(v["eligible"], a["eligible"])
            self.assertLessEqual(v["selected"], results[tag, sub, m, 64]["selected"])
            if m == "reference":
                self.assertEqual(v["selected"], w["complete"])
            self.assertEqual(v["verified"], v["exact_verified"])
            self.assertLessEqual(v["verified"], min(v["complete"], v["t2"]))
            self.assertLessEqual(v["complete"], v["valid"])
            self.assertLessEqual(v["valid"], v["selected"])

    def test_assignment(self):
        a = data("matches", "method")
        t = data("geometry", "method", "budget")
        for (tag, sub, m), r in a.items():
            g = t[tag, sub, "separate", 64]
            self.assertEqual(
                r["count"], g["selected"] - (g["complete"] if m == "incomplete" else 0)
            )
            if m == "selected":
                self.assertEqual(r["matched"], g["matched"])
                self.assertEqual(r["complete"], g["complete"])
            self.assertLessEqual(r["tied"], r["near"])
            self.assertLessEqual(r["near"], r["count"])
            self.assertLessEqual(r["panel_incompatible"], r["count"])
            for k in ("matched", "alt_matched", "witness_matched"):
                self.assertLessEqual(r[k], r["seams"])
