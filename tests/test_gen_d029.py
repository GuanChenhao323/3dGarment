"""D-029: SFT targets satisfy iron rule 2 (one seam relation per stitch) under exclude_garment / carry_declared."""
import glob
import json
import os
import shutil
import tempfile
import unittest

from sewable.gen.data import SPLITS, build_sft_jsonl, dry_run
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.gen.train import read_jsonl, target_of

SEAM = ("seam_equal", "ease", "gather")


def _violations(r):
    geo = r.get("geometry_text") if r["target_format"] == "constraints" else None
    return schema_violations(text_to_pattern(target_of(r), geometry_text=geo)[2])


class TargetCompletenessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sewable_d029_")
        dry_run(cls.tmp, n=12, seed=3)
        # flag the first seam relation of every other garment, once per label
        src, dst = os.path.join(cls.tmp, "shards"), os.path.join(cls.tmp, "shards_flagged")
        os.makedirs(dst)
        cls.n_flagged = 0
        for f in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
            with open(f) as fi, open(os.path.join(dst, os.path.basename(f)), "w") as fo:
                for i, line in enumerate(fi):
                    r = json.loads(line)
                    if i % 2 == 0:
                        c = next(c for c in r["constraints"]["constraints"] if c["type"] in SEAM)
                        c["meta"]["intent_uncertain" if i % 4 == 0 else "program_mismatch_unexplained"] = True
                        cls.n_flagged += 1
                    fo.write(json.dumps(r) + "\n")
        cls.cfg = {"tasks": {"geo2con": 1.0}, "require_image": True,
                   "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2}}
        cls.out = {}
        for mode in ("legacy", "exclude_garment", "carry_declared"):
            st = build_sft_jsonl(dst, os.path.join(cls.tmp, "renders"), os.path.join(cls.tmp, "captions.jsonl"),
                                 os.path.join(cls.tmp, mode, "sft.jsonl"), dict(cls.cfg, target_completeness=mode))
            cls.out[mode] = (st, [r for s in SPLITS for r in read_jsonl(st["paths"][s])])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_legacy_leaves_bare_stitches(self):
        st, recs = self.out["legacy"]
        self.assertGreater(self.n_flagged, 0)
        self.assertGreater(sum(bool(_violations(r)) for r in recs), 0)
        self.assertEqual(st["dropped"]["incomplete_target"], 0)

    def test_exclude_garment_refuses_incomplete_targets(self):
        st, recs = self.out["exclude_garment"]
        self.assertTrue(all(not _violations(r) for r in recs))
        n_bare_legacy = sum(bool(_violations(r)) for r in self.out["legacy"][1])
        self.assertEqual(st["dropped"]["incomplete_target"], n_bare_legacy)
        self.assertEqual(len(recs), len(self.out["legacy"][1]) - n_bare_legacy)

    def test_carry_declared_keeps_garments_and_labels(self):
        st, recs = self.out["carry_declared"]
        self.assertTrue(all(not _violations(r) for r in recs))
        self.assertEqual(len(recs), len(self.out["legacy"][1]))
        carried = sum(sum(r["meta"].get("carried_declared", {}).values()) for r in recs)
        self.assertEqual(carried, sum(st["carried_declared"].values()))
        self.assertEqual(set(st["carried_declared"]), {"intent_uncertain", "program_mismatch_unexplained"})
        for r in recs:   # the label is provenance only, never part of the target text
            self.assertNotIn("intent_uncertain", target_of(r))
            self.assertNotIn("program_mismatch", target_of(r))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            build_sft_jsonl(os.path.join(self.tmp, "shards"), None, None, os.path.join(self.tmp, "bad", "sft.jsonl"),
                            dict(self.cfg, target_completeness="infer"))


if __name__ == "__main__":
    unittest.main()
