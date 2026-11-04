"""F1 (D-030 §4): stitch_lengths_in_input adds both edge arc lengths to the geo2con input stitches only."""
import json
import os
import shutil
import tempfile
import unittest

from sewable.gen.data import SPLITS, build_sft_jsonl, dry_run
from sewable.gen.schema import text_to_pattern
from sewable.gen.train import read_jsonl, target_of


class StitchLengthsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sewable_f1_")
        dry_run(cls.tmp, n=8, seed=5)
        cfg = {"tasks": {"geo2con": 1.0}, "require_image": True, "target_completeness": "carry_declared",
               "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2}}
        cls.recs = {}
        for on in (False, True):
            st = build_sft_jsonl(os.path.join(cls.tmp, "shards"), os.path.join(cls.tmp, "renders"),
                                 os.path.join(cls.tmp, "captions.jsonl"), os.path.join(cls.tmp, str(on), "sft.jsonl"),
                                 dict(cfg, stitch_lengths_in_input=on))
            cls.recs[on] = {r["id"]: r for s in SPLITS for r in read_jsonl(st["paths"][s])}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_lengths_in_input_target_unchanged(self):
        off, on = self.recs[False], self.recs[True]
        self.assertEqual(set(off), set(on))
        self.assertGreater(len(on), 0)
        for k, r in on.items():
            self.assertEqual(target_of(r), target_of(off[k]))
            g_on, g_off = json.loads(r["geometry_text"]), json.loads(off[k]["geometry_text"])
            self.assertEqual(g_on["panels"], g_off["panels"])
            for s_on, s_off in zip(g_on["stitches"], g_off["stitches"]):
                self.assertEqual(s_on[:3], s_off)
                self.assertEqual(len(s_on), 5)
                self.assertTrue(all(x > 0 for x in s_on[3:]))

    def test_decoder_reads_same_stitches(self):
        for k, r in self.recs[True].items():
            p_on, _, pr_on = text_to_pattern(target_of(r), geometry_text=r["geometry_text"])
            off = self.recs[False][k]
            p_off, _, pr_off = text_to_pattern(target_of(off), geometry_text=off["geometry_text"])
            self.assertEqual([(s.a, s.b, s.flip) for s in p_on.stitches], [(s.a, s.b, s.flip) for s in p_off.stitches])
            self.assertEqual(pr_on, pr_off)

    def test_lengths_match_seam_relations(self):
        # seam_equal stitches have equal lengths within rounding, gather ones differ
        n = 0
        for r in self.recs[True].values():
            g = json.loads(r["geometry_text"])
            lens = {(tuple(s[0]), tuple(s[1])): (s[3], s[4]) for s in g["stitches"]}
            for c in json.loads(target_of(r))["constraints"]:
                if c[0] == "seam_equal" and (tuple(c[1]), tuple(c[2])) in lens:
                    la, lb = lens[(tuple(c[1]), tuple(c[2]))]
                    self.assertAlmostEqual(la, lb, delta=max(1.0, 0.02 * max(la, lb)))
                    n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
