import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sewable.gen.data import SPLITS, build_sft_jsonl, check_split_hygiene, dry_run, enforce_split_hygiene
from sewable.gen.grammar_check import check
from sewable.gen.schema import is_rejected, text_to_pattern
from sewable.gen.train import read_jsonl, target_of

ROOT = Path(__file__).resolve().parents[1]


class SplitHygieneTest(unittest.TestCase):
    def test_enforcement(self):
        recs = [
            {"id": "a1", "design_id": "A", "body_id": "b1", "split": "train"},
            {"id": "a2", "design_id": "A", "body_id": "b2", "split": "test"},    # design A -> test
            {"id": "c1", "design_id": "C", "body_id": "b2", "split": "train"},   # body b2 used in test -> dropped
            {"id": "d1", "design_id": "D", "body_id": "default", "split": "train"},
            {"id": "e1", "design_id": "E", "body_id": "default", "split": "test"},  # exempt shared body
            {"id": "f1", "design_id": "F", "body_id": "b9"},                       # missing split -> hashed
        ]
        keep, rep = enforce_split_hygiene(recs, {"train": 0.8, "val": 0.1, "test": 0.1}, ["default"])
        ids = {r["id"] for r in keep}
        self.assertNotIn("c1", ids)
        self.assertEqual({r["split"] for r in keep if r["design_id"] == "A"}, {"test"})
        self.assertIn("d1", ids)
        self.assertIn("e1", ids)
        self.assertEqual(rep["designs_moved"], 1)
        self.assertEqual(rep["dropped_body_overlap"], 1)
        self.assertEqual(rep["assigned_missing_split"], 1)
        self.assertEqual((rep["design_overlap"], rep["body_overlap"]), (0, 0))


class DryRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sewable_gen_")
        cls.stats = dry_run(cls.tmp, n=20, seed=3)
        cls.recs = {s: read_jsonl(cls.stats["paths"][s]) for s in SPLITS}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_files_and_hygiene(self):
        st = self.stats
        self.assertGreater(st["n_samples"], 10)
        for s in SPLITS:
            self.assertTrue(os.path.exists(st["paths"][s]))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "sft.stats.json")))
        self.assertEqual(st["hygiene_written"], {"design_overlap": 0, "body_overlap": 0})
        self.assertGreaterEqual(st["hygiene"]["designs_moved"], 1)          # injected violation repaired
        self.assertGreaterEqual(st["hygiene"]["dropped_body_overlap"], 1)   # injected leak removed
        allrecs = [r for s in SPLITS for r in self.recs[s]]
        self.assertEqual(check_split_hygiene(allrecs), {"design_overlap": 0, "body_overlap": 0})
        for s in SPLITS:
            for r in self.recs[s]:
                self.assertEqual(r["split"], s)
        self.assertGreater(sum(r["task"] == "edit" for r in allrecs), 0)

    def test_samples_are_well_formed(self):
        tasks = set()
        for s in SPLITS:
            for r in self.recs[s]:
                tasks.add(r["task"])
                roles = [m["role"] for m in r["messages"]]
                self.assertEqual(roles, ["system", "user", "assistant"])
                for p in r["images"]:
                    self.assertTrue(os.path.exists(p), p)
                n_img = sum(c["type"] == "image" for c in r["messages"][1]["content"])
                self.assertEqual(n_img, len(r["images"]))
                tgt = target_of(r)
                geo = r.get("geometry_text") if r["target_format"] == "constraints" else None
                ok, msg = check(tgt, target="constraints" if geo else "full")
                self.assertTrue(ok, msg)
                p, g, problems = text_to_pattern(tgt, geometry_text=geo)
                self.assertEqual(problems, [], r["id"])
                self.assertFalse(is_rejected(problems))
        self.assertTrue({"img2pat", "edit"} <= tasks, tasks)

    def test_pilot_mixture_is_constraint_only(self):
        out = os.path.join(self.tmp, "e0", "sft.jsonl")
        st = build_sft_jsonl(os.path.join(self.tmp, "shards"), os.path.join(self.tmp, "renders"),
                             os.path.join(self.tmp, "captions.jsonl"), out,
                             {"tasks": {"geo2con": 1.0}, "require_image": True, "limit": 3,
                              "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2}})
        # the limit caps TRAIN garments only; val / test are never truncated (a prefix limit once emptied val)
        self.assertEqual(st["train_limited"]["limit"], 3)
        self.assertLessEqual(len(read_jsonl(st["paths"]["train"])), 3)
        self.assertGreater(len(read_jsonl(st["paths"]["val"])) + len(read_jsonl(st["paths"]["test"])), 0)
        for s in SPLITS:
            for r in read_jsonl(st["paths"][s]):
                self.assertEqual(r["task"], "geo2con")
                self.assertEqual(len(r["images"]), 1)
                self.assertNotIn('"panels"', target_of(r))

    def test_script_dry_run(self):
        out = os.path.join(self.tmp, "script")
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_sft_data.py"), "--dry-run",
                              "--out-dir", out, "--n", "8"], capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertGreater(json.loads(res.stdout)["n_samples"], 0)


if __name__ == "__main__":
    unittest.main()
