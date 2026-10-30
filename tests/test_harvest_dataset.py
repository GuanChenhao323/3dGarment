import json
import shutil
import tempfile
import unittest
from pathlib import Path

from sewable.core import ConstraintGraph, Pattern
from sewable.harvest import HARVEST_VERSION
from sewable.harvest.dataset import assign_split, build_shards, check_split_hygiene
from sewable.harvest.reinstantiate import find_garment_dirs, harvest_directory, harvest_garment_dir, reflag_directory
from sewable.harvest.stub import write_fake_gcd


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="sewable_harvest_"))
        cls.gcd = cls.tmp / "gcd"
        cls.dirs = write_fake_gcd(cls.gcd, n_designs=12, n_random_bodies=4, seed=3)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_layout_walk(self):
        found = find_garment_dirs(self.gcd)
        self.assertEqual(len(found), 24)
        rec = harvest_garment_dir(found[0], "fake")
        self.assertEqual(rec["mode"], "hooks")
        self.assertTrue(rec["reinstantiation"]["match"])
        # D-012: <batch>__<body_folder>__<design_id> inside the GCD layout
        self.assertEqual(rec["id"], f"{rec['batch']}__{rec['body_folder']}__{rec['design_id']}")

    def test_harvest_directory_writes_files(self):
        out = self.tmp / "harvest"
        summary = harvest_directory(self.gcd, out, workers=1, pygarment="fake")
        self.assertEqual(summary["n_garments"], 24)
        self.assertEqual(summary["n_errors"], 0)
        self.assertEqual(summary["modes"], {"hooks": 24})
        self.assertEqual(summary["consistency_pass"], 24)
        lines = [json.loads(l) for l in (out / "harvest_index.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 24)
        p = Pattern.load(lines[0]["pattern_path"])
        g = ConstraintGraph.load(lines[0]["constraints_path"])
        self.assertEqual(g.validate_against(p), [])
        self.assertEqual(g.meta["harvest_version"], HARVEST_VERSION)
        self.assertEqual(p.meta["harvest_version"], HARVEST_VERSION)

    def test_reflag_is_idempotent_on_a_fresh_harvest(self):
        # index lines carry quarantined: null; reflag must re-apply the D-020 filter without changing counts
        out = self.tmp / "harvest_reflag"
        harvest_directory(self.gcd, out, workers=1, pygarment="fake")
        before = [json.loads(l) for l in (out / "harvest_index.jsonl").read_text().splitlines()]
        r = reflag_directory(out)
        after = [json.loads(l) for l in (out / "harvest_index.jsonl").read_text().splitlines()]
        self.assertEqual(r["n_intent_uncertain"], sum(d["n_intent_uncertain"] for d in before))
        self.assertEqual([d["counts"] for d in after], [d["counts"] for d in before])
        self.assertEqual(ConstraintGraph.load(after[0]["constraints_path"]).meta["label_filter"], "D-020")

    def test_fallback_without_pygarment(self):
        out = self.tmp / "harvest_none"
        summary = harvest_directory(self.gcd, out, workers=2, pygarment="none")
        self.assertEqual(summary["modes"], {"fallback": 24})
        line = json.loads((out / "harvest_index.jsonl").read_text().splitlines()[0])
        g = ConstraintGraph.load(line["constraints_path"])
        self.assertEqual(g.meta["harvest_mode"], "fallback")
        self.assertTrue(all(c.provenance == "derived" for c in g.constraints))

    def test_shards_and_splits_are_leak_free(self):
        out = self.tmp / "shards"
        cfg = {"pygarment": "fake", "shard_size": 4, "fractions": {"train": 0.5, "val": 0.25, "test": 0.25}, "seed": 7}
        stats = build_shards(self.gcd, out, cfg)
        self.assertTrue((out / "splits.json").exists())
        self.assertTrue((out / "stats.json").exists())
        self.assertEqual(stats["leak_check"], [])
        self.assertEqual(stats["n_samples"] + stats["n_dropped"], 24)
        self.assertGreater(stats["n_samples"], 0)
        for t in ("seam_equal", "mirror", "dart", "dimension"):
            self.assertGreater(stats["constraint_counts"].get(t, 0), 0)
        self.assertIn("harvested", stats["constraint_counts_by_provenance"])
        rows = []
        for f in sorted((out / "shards").glob("*.jsonl")):
            for raw in f.read_text().splitlines():
                row = json.loads(raw)
                self.assertEqual(set(row), {"id", "design_id", "body_id", "pattern", "constraints", "split", "split_source"})
                self.assertTrue(f.name.startswith(row["split"]))
                p, g = Pattern.from_json(row["pattern"]), ConstraintGraph.from_json(row["constraints"])
                self.assertEqual(g.validate_against(p), [])
                rows.append(row)
        self.assertEqual(len(rows), stats["n_samples"])
        self.assertEqual(check_split_hygiene(rows), [])
        splits = json.loads((out / "splits.json").read_text())
        designs = [set(splits["splits"][s]["designs"]) for s in ("train", "val", "test")]
        self.assertFalse(designs[0] & designs[1] or designs[0] & designs[2] or designs[1] & designs[2])
        bodies = [set(splits["splits"][s]["bodies"]) - {"neutral"} for s in ("train", "val", "test")]
        self.assertFalse(bodies[0] & bodies[1] or bodies[0] & bodies[2] or bodies[1] & bodies[2])
        self.assertEqual(splits["leak_check"], [])

    def test_shards_from_harvested_dir(self):
        hdir = self.tmp / "harvest_for_shards"
        harvest_directory(self.gcd, hdir, pygarment="fake")
        stats = build_shards(self.gcd, self.tmp / "shards2", {"harvested_dir": str(hdir)})
        self.assertEqual(stats["modes"].get("hooks"), stats["n_samples"])

    def test_split_is_stable_and_hygiene_detects_leaks(self):
        fr = {"train": 0.8, "val": 0.1, "test": 0.1}
        self.assertEqual(assign_split("design:x", fr, 0), assign_split("design:x", fr, 0))
        leaky = [{"design_id": "a", "body_id": "b1", "split": "train"}, {"design_id": "a", "body_id": "b2", "split": "test"},
                 {"design_id": "c", "body_id": "b1", "split": "val"}, {"design_id": "d", "body_id": "neutral", "split": "test"},
                 {"design_id": "e", "body_id": "neutral", "split": "train"}]
        probs = check_split_hygiene(leaky)
        self.assertEqual(len(probs), 2)    # design a, body b1; the shared neutral body is exempt


if __name__ == "__main__":
    unittest.main()
