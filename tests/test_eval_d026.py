"""D-026: a constrained prediction with a stitch lacking a seam relation (or an edge in two relations) is a schema
rejection in sewability counts, kept in the denominator and never graded as plain."""
import json
import unittest

from sewable.core import ConstraintGraph, seam_relations_from_stitches
from sewable.eval.fixtures import clean_bodice
from sewable.eval.protocols import _constrained_arm
from sewable.eval.sewability import aggregate_spr, rejection_census, schema_rejection
from sewable.gen.schema import pattern_to_text, schema_violations, text_to_pattern


def _drop_one(g: ConstraintGraph) -> ConstraintGraph:
    h = ConstraintGraph(meta=dict(g.meta))
    seams = [c for c in g.constraints if c.type in ("seam_equal", "ease", "gather")]
    for c in g.constraints:
        if c is not seams[0]:
            h.constraints.append(c)
    return h


class SchemaRejectionTest(unittest.TestCase):
    def test_unrelated_stitch_is_rejected_not_plain(self):
        p = clean_bodice()
        g = seam_relations_from_stitches(p)
        self.assertEqual(schema_rejection(p, g), [])
        v = schema_rejection(p, _drop_one(g))
        self.assertEqual(len(v), 1)
        self.assertIn("has no seam relation", v[0])

    def test_decoder_records_violations_in_graph_meta(self):
        p = clean_bodice()
        text = pattern_to_text(p, _drop_one(seam_relations_from_stitches(p)))
        q, g, probs = text_to_pattern(text)
        self.assertTrue(schema_violations(probs))
        self.assertEqual(g.meta["schema_violations"], schema_violations(probs))
        self.assertTrue(schema_rejection(q, g))
        # a clash the decoder skipped is invisible in the graph itself; the persisted meta still rejects
        ok = seam_relations_from_stitches(p)
        ok.meta["schema_violations"] = ["constraint #3: edge ('front', 1) already in seam relation p:0; skipped"]
        self.assertTrue(schema_rejection(p, ok))

    def test_rejection_census_one_denominator(self):
        p = clean_bodice()
        g = seam_relations_from_stitches(p)
        items = [{"id": "a", "pattern": p, "graph": g},
                 {"id": "b", "pattern": p, "graph": _drop_one(g)},
                 {"id": "c", "pattern": None, "graph": None}]
        s, rows = rejection_census(items)
        self.assertEqual((s["n_patterns"], s["n_rejected"], s["n_graded"], s["n_graded_pass"]), (3, 2, 1, 1))
        self.assertAlmostEqual(s["rejection_rate"] + s["graded_pass_rate"] + s["graded_fail_rate"], 1.0)
        self.assertEqual(s["rejection_reasons"], {"stitch_without_relation": 1, "parse_failure": 1})
        self.assertEqual({r["pattern"] for r in rows}, {"a"})   # the rejected pattern is never graded

    def test_gather_below_floor_is_its_own_reason(self):
        # D-027: a gather written with r < 1 + GATHER_MIN is dropped by the decoder; the bare stitch is a D-026
        # rejection reported as gather_below_floor, not folded into stitch_without_relation
        p = clean_bodice()
        o = json.loads(pattern_to_text(p, seam_relations_from_stitches(p)))
        o["constraints"][0] = ["gather"] + o["constraints"][0][1:3] + [1.045]
        q, g, probs = text_to_pattern(json.dumps(o))
        self.assertTrue(any("declared gather below floor" in x for x in g.meta["schema_violations"]))
        s, _ = rejection_census([{"id": "a", "pattern": q, "graph": g}])
        self.assertEqual(s["rejection_reasons"], {"gather_below_floor": 1})
        o["constraints"][1] = o["constraints"][1][:1] + []   # a second, unrelated bare stitch keeps both reasons
        q, g, _ = text_to_pattern(json.dumps(o))
        s, _ = rejection_census([{"id": "a", "pattern": q, "graph": g}])
        self.assertEqual(s["rejection_reasons"], {"gather_below_floor": 1, "stitch_without_relation": 1})

    def test_aggregate_spr_rejected_never_passes(self):
        ok = [{"level": "T0", "check": "loop", "status": "pass"}, {"level": "T1", "check": "closure", "status": "pass"},
              {"level": "T2", "check": "seam_length", "status": "pass"}]
        res = aggregate_spr([ok, ok], rejected=[False, True])["all"]
        self.assertEqual((res["n"], res["n_spr"], res["n_rejected"]), (2, 1, 1))
        self.assertAlmostEqual(res["rejection_rate"], 0.5)
        self.assertAlmostEqual(res["t2_pass_rate"], 0.5)
        self.assertNotIn("rejection_rate", aggregate_spr([ok])["all"])

    def test_constrained_arm_flag(self):
        self.assertFalse(_constrained_arm({"name": "aipparel"}))
        self.assertTrue(_constrained_arm({"name": "ours", "freeform": False}))
        self.assertTrue(_constrained_arm({"name": "ours", "constrained": True}))


if __name__ == "__main__":
    unittest.main()
