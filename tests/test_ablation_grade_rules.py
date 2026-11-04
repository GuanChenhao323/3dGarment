"""D-033 (b): seam-level (program rule) all-correct view in scripts/ablation_grade.py."""
import glob
import json
import os
import shutil
import tempfile
import unittest

from scripts.ablation_grade import grade_view, paired_bootstrap, rule_index
from sewable.gen.data import SPLITS, build_sft_jsonl, dry_run
from sewable.gen.train import read_jsonl, target_of

SEAM = ("seam_equal", "ease", "gather")


class RuleViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sewable_d033_")
        dry_run(cls.tmp, n=8, seed=7)
        # every garment: all seam relations in one rule, so the rule size is the stitch count
        src, dst = os.path.join(cls.tmp, "shards"), os.path.join(cls.tmp, "shards_rules")
        os.makedirs(dst)
        for f in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
            with open(f) as fi, open(os.path.join(dst, os.path.basename(f)), "w") as fo:
                for line in fi:
                    r = json.loads(line)
                    for c in r["constraints"]["constraints"]:
                        if c["type"] in SEAM:
                            c.setdefault("meta", {})["rule_seq"] = 0
                    fo.write(json.dumps(r) + "\n")
        cfg = {"tasks": {"geo2con": 1.0}, "require_image": True, "target_completeness": "carry_declared",
               "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2}}
        st = build_sft_jsonl(dst, os.path.join(cls.tmp, "renders"), os.path.join(cls.tmp, "captions.jsonl"),
                             os.path.join(cls.tmp, "sft", "sft.jsonl"), cfg)
        cls.recs = [r for s in SPLITS for r in read_jsonl(st["paths"][s])]
        cls.rules = rule_index(dst, {r["garment_id"] for r in cls.recs})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_perfect_prediction_all_rules_correct(self):
        raw = {r["id"]: {"text": target_of(r)} for r in self.recs}
        g = grade_view(raw, self.recs, rules=self.rules)
        sl = g["seam_level"]
        self.assertEqual(sl["rules"], len(self.recs))
        self.assertEqual(sl["all_correct"], 1.0)
        self.assertEqual(sl["unmapped_relations_as_own_rule"], 0)

    def test_one_dropped_relation_fails_its_rule(self):
        raw = {}
        for r in self.recs:
            t = json.loads(target_of(r))
            k = next(i for i, c in enumerate(t["constraints"]) if c[0] in SEAM)
            t["constraints"][k] = ["seam_equal", t["constraints"][k][2], t["constraints"][k][1]] \
                if t["constraints"][k][0] != "seam_equal" else ["gather", t["constraints"][k][1], t["constraints"][k][2], 1.5]
            raw[r["id"]] = {"text": json.dumps(t)}
        g = grade_view(raw, self.recs, rules=self.rules)
        self.assertEqual(g["seam_level"]["all_correct"], 0.0)
        ok = {r["id"]: {"text": target_of(r)} for r in self.recs}
        d = paired_bootstrap(g["per_record"], grade_view(ok, self.recs, rules=self.rules)["per_record"], n_boot=50)
        self.assertAlmostEqual(d["rule_all_correct"]["diff"], -1.0)


if __name__ == "__main__":
    unittest.main()


class RatioGuardTest(RuleViewTest):
    """F1 guard (plan §4): threshold agreement and recall where the GT type disagrees with the ratio threshold."""

    def test_guard_on_perfect_and_on_threshold_follower(self):
        import scripts.ablation_grade as ag
        from sewable.gen.schema import text_to_pattern

        perfect = {r["id"]: {"text": target_of(r)} for r in self.recs}
        rg = grade_view(perfect, self.recs)["ratio_guard"]
        self.assertGreater(rg["pred_decisions"], 0)
        # a prediction that relabels every ease / gather by the threshold agrees fully and misses the disagree subset
        follower = {}
        for r in self.recs:
            tp_, _, _ = text_to_pattern(target_of(r), geometry_text=r["geometry_text"], provenance="harvested")
            t = json.loads(target_of(r))
            for c in t["constraints"]:
                if c[0] in ("ease", "gather"):
                    la, lb = tp_.edge(tuple(c[1])).length(), tp_.edge(tuple(c[2])).length()
                    c[0] = "ease" if max(la, lb) / min(la, lb) <= ag.RATIO_EASE_MAX else "gather"
            follower[r["id"]] = {"text": json.dumps(t)}
        rf = grade_view(follower, self.recs)["ratio_guard"]
        self.assertEqual(rf["agree_share"], 1.0)
        for t in ("ease", "gather"):
            if rf["disagree_recall"][t]["n"]:
                self.assertEqual(rf["disagree_recall"][t]["recall"], 0.0)
                self.assertEqual(rg["disagree_recall"][t]["recall"], 1.0)
