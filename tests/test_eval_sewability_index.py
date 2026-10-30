import unittest

from sewable.core import Constraint, ConstraintGraph, seam_relations_from_stitches
from sewable.core.synth import inject_seam_error
from sewable.eval.fixtures import clean_bodice
from sewable.eval.index import manufacturability_index
from sewable.eval.sewability import (aggregate_spr, census_summary, level_status, seam_census, seam_rows,
                                     spr_from_report, t2_from_report, t2_proxy)


def item(level, check, status, value=None, unit=""):
    return {"level": level, "check": check, "status": status, "ids": {}, "value": value, "threshold": None, "unit": unit, "message": ""}


PASS = [item("T0", "loop", "pass"), item("T1", "closure", "pass"), item("T2", "seam_length", "pass", 0.2, "mm")]
T2FAIL = [item("T0", "loop", "pass"), item("T1", "closure", "pass"), item("T2", "seam_length", "fail", 4.6, "mm"),
          item("T2", "seam_length", "pass", 0.1, "mm")]
T0FAIL = [item("T0", "loop", "fail"), item("T1", "skipped", "skip"), item("T2", "skipped", "skip")]


class SeamCensusTest(unittest.TestCase):
    def test_clean_vs_injected(self):
        p = clean_bodice()
        g = seam_relations_from_stitches(p)
        clean = seam_census([(p, g)])["summary"]
        self.assertEqual(clean["frac_plain_gt_3mm"], 0.0)
        self.assertEqual(clean["n_plain"], 5)
        q = inject_seam_error(p, 0, 5.0)
        bad = seam_census([(q, g)])["summary"]
        # the injected vertex (underarm) is shared by the side seam and the armhole: both seams break
        self.assertAlmostEqual(bad["frac_plain_gt_3mm"], 2 / 5)
        self.assertAlmostEqual(bad["frac_plain_gt_1mm"], 2 / 5)
        self.assertGreater(bad["dL_max_mm"], 3.0)
        self.assertEqual(bad["frac_patterns_any_plain_gt_3mm"], 1.0)
        self.assertFalse(t2_proxy(q, g))
        self.assertTrue(t2_proxy(p, g))

    def test_intent_comes_from_declaration_not_measurement(self):
        p = clean_bodice(ease=0.03, ease_type="ease")
        st = p.stitches[2]
        g = ConstraintGraph()
        for k, s in enumerate(p.stitches):
            if k in (2, 3):
                g.add(Constraint("ease", {"a": s.b, "b": s.a, "r_max": 0.03}, "harvested"))
            else:
                g.add(Constraint("seam_equal", {"a": s.a, "b": s.b}, "harvested"))
        rows = seam_rows(p, g)
        self.assertEqual(rows[2]["intent"], "ease")
        self.assertEqual(rows[2]["status"], "pass")
        # the same geometry judged as plain (no declaration) fails: 3 % of a ~190 mm armhole is > 3 mm
        plain = seam_rows(p, seam_relations_from_stitches(type(p).from_json(_as_plain(p.to_json()))))
        self.assertEqual(plain[2]["intent"], "plain")
        self.assertEqual(plain[2]["status"], "fail")

    def test_intent_missing_flagged(self):
        p = clean_bodice()
        for s in p.stitches:
            s.type = "unknown"
        rows = seam_rows(p)
        self.assertTrue(all(r["intent_missing"] and r["intent"] == "plain" for r in rows))
        self.assertEqual(census_summary(rows)["frac_intent_missing"], 1.0)


def _as_plain(d):
    for s in d["stitches"]:
        s["type"] = "plain"
    return d


class ReportAggregationTest(unittest.TestCase):
    def test_spr_rules(self):
        self.assertTrue(spr_from_report({"items": PASS}))
        self.assertFalse(spr_from_report({"items": T2FAIL}))
        self.assertFalse(spr_from_report(T0FAIL))            # T0 fail -> T1/T2 skipped -> counted as fail
        self.assertTrue(spr_from_report(T0FAIL, t0_fail_counts_as_fail=False))
        self.assertFalse(t2_from_report(T0FAIL))
        self.assertEqual(level_status(PASS, "T3"), "not_evaluated")

    def test_aggregate(self):
        a = aggregate_spr([{"items": PASS}, {"items": T2FAIL}, T0FAIL, PASS], strata=["a", "a", "b", "b"])
        self.assertEqual(a["all"]["n"], 4)
        self.assertAlmostEqual(a["all"]["spr"], 0.5)
        self.assertEqual(a["all"]["fail_counts"]["T2:seam_length"], 1)
        self.assertAlmostEqual(a["strata"]["a"]["spr"], 0.5)
        lo, hi = a["all"]["spr_ci"]
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_report_object(self):
        try:
            from sewable.check import check_pattern
        except Exception:  # noqa: BLE001
            self.skipTest("sewable.check not available")
        p = clean_bodice()
        g = seam_relations_from_stitches(p)
        self.assertTrue(spr_from_report(check_pattern(p, g)))
        r = check_pattern(inject_seam_error(p, 0, 6.0), g)
        self.assertFalse(spr_from_report(r))
        self.assertTrue(manufacturability_index(r)["hard_fail"])


class IndexTest(unittest.TestCase):
    def test_t2_fail_is_hard_fail(self):
        m = manufacturability_index({"items": T2FAIL})
        self.assertTrue(m["hard_fail"])
        self.assertIn("sewability", m["hard_fail_layers"])
        self.assertEqual(m["status"], "fail")
        self.assertEqual(m["layers"]["sewability"]["worst_seam_mm"], 4.6)
        self.assertFalse(m["layers"]["sewability"]["spr"])

    def test_incomplete_without_export_and_solver(self):
        m = manufacturability_index({"items": PASS})
        self.assertFalse(m["hard_fail"])
        self.assertEqual(m["status"], "incomplete")
        self.assertEqual(set(m["not_evaluated"]), {"format", "solvability"})

    def test_pass_with_all_layers(self):
        items = PASS + [item("T3", "roundtrip", "pass"), item("T4", "marker", "pass")]
        m = manufacturability_index({"items": items}, compiled={"pieces": {"front": {"provenance": "derived"}}},
                                    nest={"utilisation": 0.78}, sim={"success": False, "seam_alignment_mm": {"0": 0.4}},
                                    solve={"converged": True, "unsolvable": [], "max_residual_mm": 0.01})
        self.assertEqual(m["status"], "pass")                       # a failed simulation is soft, never a hard fail
        self.assertEqual(m["layers"]["nesting"]["utilisation"], 0.78)
        self.assertEqual(m["layers"]["simulation"]["seam_alignment_max_mm"], 0.4)
        self.assertEqual(m["layers"]["format"]["n_pieces"], 1)
        self.assertNotIn("score", m)

    def test_unsolvable_and_t0(self):
        m = manufacturability_index({"items": PASS}, solve={"converged": False, "unsolvable": ["h:3"]})
        self.assertIn("solvability", m["hard_fail_layers"])
        m = manufacturability_index({"items": T0FAIL})
        self.assertIn("format", m["hard_fail_layers"])


if __name__ == "__main__":
    unittest.main()
