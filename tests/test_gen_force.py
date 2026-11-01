"""D-030 §3(a): forced completion appends one model-declared seam relation per bare stitch."""
import json
import os
import shutil
import tempfile
import unittest

from sewable.gen.data import build_sft_jsonl, dry_run
from sewable.gen.force import bare_stitches, complete, constraints_end
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.gen.train import read_jsonl, target_of

SEAM = ("seam_equal", "ease", "gather")


class FakeLM:
    """Prefers the relation the GT declares on that stitch; writes the GT factor."""

    def __init__(self, gt_rel):
        self.gt = gt_rel      # head text -> factor text (None for seam_equal)
        self.calls = 0

    def logprob_many(self, prefix, conts):
        self.calls += 1
        return [0.0 if any(c.startswith(h) for h in self.gt) else -5.0 - i for i, c in enumerate(conts)]

    def greedy(self, prefix, n):
        for h, f in self.gt.items():
            if prefix.endswith(h):
                return f"{f}]}}"
        return "x"


def _seams(text, geo):
    _, g, _ = text_to_pattern(text, geometry_text=geo)
    key = lambda c: (c.type, tuple(c.args["a"]), tuple(c.args["b"]),
                     round(float(c.args.get("r", c.args.get("r_max", 0.0))), 3))
    return sorted(key(c) for c in g.constraints if c.type in SEAM)


class ForceCompleteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sewable_force_")
        dry_run(cls.tmp, n=8, seed=3)
        st = build_sft_jsonl(os.path.join(cls.tmp, "shards"), os.path.join(cls.tmp, "renders"),
                             os.path.join(cls.tmp, "captions.jsonl"), os.path.join(cls.tmp, "g", "sft.jsonl"),
                             {"tasks": {"geo2con": 1.0}, "require_image": True})
        cls.rec = next(r for s in ("train", "val", "test") for r in read_jsonl(st["paths"][s])
                       if sum(c[0] in SEAM for c in json.loads(target_of(r))["constraints"]) >= 3)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _drop(self, n):
        obj = json.loads(target_of(self.rec))
        idx = [i for i, c in enumerate(obj["constraints"]) if c[0] in SEAM][:n]
        dropped = [obj["constraints"][i] for i in idx]
        obj["constraints"] = [c for i, c in enumerate(obj["constraints"]) if i not in idx]
        return json.dumps(obj, separators=(",", ":")), dropped

    def test_completion_restores_declared_relations(self):
        geo = self.rec["geometry_text"]
        text, dropped = self._drop(2)
        self.assertEqual(len(bare_stitches(text, geo)), 2)
        gt = {}
        for c in dropped:
            a, b = (json.dumps(x, separators=(",", ":")) for x in c[1:3])
            gt[f'{c[0]}",{a},{b}' + ("]" if c[0] == "seam_equal" else ",")] = None if c[0] == "seam_equal" else c[3]
        out, recs = complete(text, geo, FakeLM(gt))
        self.assertEqual(schema_violations(text_to_pattern(out, geometry_text=geo)[2]), [])
        self.assertEqual(_seams(out, geo), _seams(target_of(self.rec), geo))
        self.assertEqual([r["forced"] for r in recs], [True, True])
        self.assertTrue(all(r["type"] in SEAM for r in recs))

    def test_no_bare_stitch_is_untouched(self):
        t = target_of(self.rec)
        self.assertEqual(complete(t, self.rec["geometry_text"], FakeLM({})), (t, []))

    def test_unparsable_text_is_reported_not_forced(self):
        text, _ = self._drop(1)
        cut = text[: constraints_end(text)]          # truncated output: not valid JSON
        out, recs = complete(cut, self.rec["geometry_text"], FakeLM({}))
        self.assertEqual(out, cut)
        self.assertTrue(recs and all(not r["forced"] and r["reason"] == "unparsable" for r in recs))

    def test_missing_factor_leaves_stitch_bare(self):
        text, dropped = self._drop(1)
        geo = self.rec["geometry_text"]
        a, b = (json.dumps(x, separators=(",", ":")) for x in dropped[0][1:3])

        class GatherNoFactor(FakeLM):
            def logprob_many(self, prefix, conts):
                return [0.0 if c.startswith(f'gather",{a},{b},') else -9.0 for c in conts]
        out, recs = complete(text, geo, GatherNoFactor({}))
        self.assertEqual(recs[0]["reason"], "no_factor")
        self.assertEqual(len(bare_stitches(out, geo)), 1)


if __name__ == "__main__":
    unittest.main()
