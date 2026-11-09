"""D-042 (iii) item 3: the grader's view check (input condition and vocabulary must match the prediction records)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import ablation_grade as ag  # noqa: E402

V1_GEO = '{"panels":[{"name":"a","edges":[["line"],["arc",375,0,"L"]]}]}'
V2_GEO = '{"panels":[{"name":"a","edges":[["line"],["arc",-12.3]]}]}'
NO_ARC = '{"panels":[{"name":"a","edges":[["line"],["line"]]}]}'
PERT = {"seed": 0, "seam_errors": [[0, 3.1]]}


def rec(i, geo, pert=None, vocab=None):
    meta = {"perturb_geometry": pert}
    if vocab:
        meta["vocab"] = vocab
    return {"id": f"g{i}:geo2con", "geometry_text": geo, "meta": meta}


class VocabTest(unittest.TestCase):
    def test_stamp_wins(self):
        self.assertEqual(ag.record_vocab(rec(0, V1_GEO, vocab="sgsl-2")), "sgsl-2")

    def test_read_from_arcs(self):
        self.assertEqual(ag.record_vocab(rec(0, V1_GEO)), "sgsl-1")
        self.assertEqual(ag.record_vocab(rec(0, V2_GEO)), "sgsl-2")
        self.assertEqual(ag.record_vocab(rec(0, json.dumps(V1_GEO))), "sgsl-1")   # escaped inside a JSON string
        self.assertIsNone(ag.record_vocab(rec(0, NO_ARC)))


class ViewCheckTest(unittest.TestCase):
    def run_check(self, pred, view, exempt=()):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.jsonl")
            with open(p, "w") as f:
                for r in view:
                    f.write(json.dumps(r) + "\n")
            return ag.check_views(pred, [["b", p]], exempt)["views"]["b"]

    def test_match(self):
        pred = [rec(0, V2_GEO, PERT, "sgsl-2"), rec(1, NO_ARC, PERT, "sgsl-2")]
        self.assertTrue(self.run_check(pred, [rec(0, V2_GEO, PERT), rec(1, NO_ARC, PERT)])["ok"])

    def test_condition_mismatch(self):
        v = self.run_check([rec(0, V2_GEO, PERT, "sgsl-2")], [rec(0, V2_GEO, None, "sgsl-2")])
        self.assertEqual(v["condition_mismatch"], 1)
        self.assertFalse(v["ok"])

    def test_vocab_mismatch(self):
        v = self.run_check([rec(0, V2_GEO, None, "sgsl-2")], [rec(0, V1_GEO, None)])
        self.assertEqual(v["vocab_mismatch"], 1)
        self.assertFalse(v["ok"])

    def test_no_shared_ids_fails(self):
        self.assertFalse(self.run_check([rec(0, V2_GEO)], [rec(5, V2_GEO)])["ok"])

    def test_exempt_is_recorded(self):
        v = self.run_check([rec(0, V2_GEO, PERT)], [rec(0, V1_GEO, None)], exempt=("b",))
        self.assertFalse(v["ok"])
        self.assertTrue(v["exempt"])


if __name__ == "__main__":
    unittest.main()
