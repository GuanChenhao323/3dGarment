import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from sewable.harvest.dataset import (batch_and_design, build_shards, check_split_hygiene, load_official_split,
                                     split_overlap)
from sewable.harvest.reinstantiate import harvest_directory
from sewable.harvest.stub import NEUTRAL_BODY, FakePygarment, sample_body, sample_design

# design id -> (kind, [batches on disk]); every batch gets default_body/ and random_body/ (own random body each)
TREE = {
    "rand_AA00001": ("shirt", [0, 1]),           # listed twice in training (duplicated batch) -> kept once, batch 0
    "rand_XX00002": ("gathered_skirt", [0, 1]),  # training in batch 0, test in batch 1 -> removed everywhere
    "rand_BB00003": ("dart_skirt", [0]),         # validation
    "rand_CC00004": ("shirt", [1]),              # test
    "rand_DD00005": ("gathered_skirt", [0]),     # training
    "rand_QQ00006": ("dart_skirt", [1]),         # test, quarantined via harvest_summary.json
    "rand_MM00007": ("shirt", [0]),              # training, reinstantiation mismatch flag only (kept)
    "rand_EE00008": ("dart_skirt", [0]),         # on disk, not in the official split
}
OFFICIAL = {
    "training": ["garments_5000_1/default_body/rand_AA00001", "garments_5000_0/default_body/rand_AA00001",
                 "garments_5000_0/default_body/rand_XX00002", "garments_5000_0/default_body/rand_DD00005",
                 "garments_5000_0/default_body/rand_MM00007"],
    "validation": ["garments_5000_0/default_body/rand_BB00003"],
    "test": ["garments_5000_1/default_body/rand_XX00002", "garments_5000_1/default_body/rand_CC00004",
             "garments_5000_1/default_body/rand_QQ00006"],
}


def write_tree(root: Path) -> None:
    rng = np.random.default_rng(11)
    fake = FakePygarment()
    for did, (kind, batches) in TREE.items():
        design = sample_design(kind, rng)
        for b in batches:
            for sub, body in (("default_body", dict(NEUTRAL_BODY)), ("random_body", sample_body(rng))):
                gdir = root / f"garments_5000_{b}" / sub / did
                gdir.mkdir(parents=True, exist_ok=True)
                (gdir / f"{did}_specification.json").write_text(json.dumps(fake.build_spec(design, body, name=did)))
                (gdir / f"{did}_design_params.yaml").write_text(yaml.safe_dump({"design": design}, sort_keys=False))
                (gdir / f"{did}_body_measurements.yaml").write_text(yaml.safe_dump({"body": body}, sort_keys=False))


def read_rows(out: Path):
    return [json.loads(r) for f in sorted((out / "shards").glob("*.jsonl")) for r in f.read_text().splitlines()]


class OfficialSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="sewable_split_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.gcd = cls.tmp / "gcd"
        write_tree(cls.gcd)
        cls.split_file = cls.tmp / "official.json"
        cls.split_file.write_text(json.dumps(OFFICIAL))
        # harvest once, then mark the D-009 cases in the harvested outputs
        cls.hdir = cls.tmp / "harvest"
        harvest_directory(cls.gcd, cls.hdir, pygarment="fake")
        summ = json.loads((cls.hdir / "harvest_summary.json").read_text())
        summ["quarantined"].append({"id": "garments_5000_1__default_body__rand_QQ00006",     # D-012 sample id
                                    "reason": "re-instantiated topology differs"})
        (cls.hdir / "harvest_summary.json").write_text(json.dumps(summ))
        index = [json.loads(l) for l in (cls.hdir / "harvest_index.jsonl").read_text().splitlines()]
        for line in index:
            if line["design_id"] == "rand_QQ00006" and line["body_id"] != "neutral":    # quarantine via graph meta
                g = json.loads(Path(line["constraints_path"]).read_text())
                g["meta"]["quarantined"] = "edge count differs"
                Path(line["constraints_path"]).write_text(json.dumps(g))
            if line["design_id"] == "rand_MM00007":                                     # mismatch, not quarantined
                p = json.loads(Path(line["pattern_path"]).read_text())
                p["meta"]["reinstantiation"] = {"match": False, "topology_equal": True, "vertex_dev_p95_mm": 6.5}
                Path(line["pattern_path"]).write_text(json.dumps(p))
        # no body-held-out probe here (hashed bodies); D-016 probe tests: tests/test_harvest_split_d016.py
        cls.cfg = {"mode": "official_deleaked", "official_split": str(cls.split_file), "shard_size": 3,
                   "body_heldout_frac": 0.0}
        cls.out = cls.tmp / "shards"
        cls.stats = build_shards(cls.gcd, cls.out, {**cls.cfg, "harvested_dir": str(cls.hdir)})
        cls.splits = json.loads((cls.out / "splits.json").read_text())
        cls.rows = read_rows(cls.out)

    def test_parse_and_load(self):
        self.assertEqual(batch_and_design("garments_5000_12/default_body/rand_ZK80S8ZV7Q"),
                         ("garments_5000_12", "rand_ZK80S8ZV7Q"))
        self.assertEqual(batch_and_design(r"D:\gcd\garments_5000_3\random_body\rand_Q"), ("garments_5000_3", "rand_Q"))
        off = load_official_split(self.split_file)
        self.assertEqual(off["n_listed"], {"train": 5, "val": 1, "test": 3})
        self.assertEqual(off["assign"]["rand_AA00001"], ("garments_5000_0", "train"))
        self.assertNotIn("rand_XX00002", off["assign"])

    def test_removed_list_exact(self):
        self.assertEqual(self.splits["removed"],
                         [{"design_id": "rand_XX00002", "splits": ["train", "test"], "reason": "cross_split_design_id"}])
        self.assertNotIn("rand_XX00002", {r["design_id"] for r in self.rows})
        self.assertEqual(self.stats["n_removed_designs"], 1)
        self.assertEqual(self.stats["n_removed_garments"], 4)     # 2 batches x (default + random body)

    def test_duplicates_kept_once(self):
        self.assertEqual(self.splits["duplicates"],
                         [{"design_id": "rand_AA00001", "split": "train", "path": "garments_5000_1/default_body/rand_AA00001",
                           "kept": "garments_5000_0/default_body/rand_AA00001"}])
        aa = [r for r in self.rows if r["design_id"] == "rand_AA00001"]
        self.assertEqual(len(aa), 2)                              # batch 0 default + random body only
        self.assertEqual(len({r["body_id"] for r in aa}), 2)
        self.assertEqual(self.stats["n_duplicates"], 1)
        self.assertEqual(self.stats["n_duplicate_batch_garments"], 2)   # batch 1 default + random body
        # the harvest index records each garment's `dir`, so no batch has to be recovered by walking the tree
        self.assertEqual(self.stats["n_dir_recovered"], 0)

    def test_random_bodies_train_only(self):
        # D-016: val/test are default_body only; random bodies of train designs (and of designs absent from the
        # official file) train, random bodies of val/test designs are dropped
        want = {"rand_AA00001": "train", "rand_DD00005": "train", "rand_MM00007": "train", "rand_EE00008": "train",
                "rand_BB00003": "val", "rand_CC00004": "test"}
        for r in self.rows:
            self.assertEqual(r["split"], want[r["design_id"]], r["id"])
            if r["split"] != "train":
                self.assertEqual(r["body_id"], "neutral", r["id"])
        self.assertEqual({r["design_id"] for r in self.rows if r["body_id"] != "neutral"},
                         {"rand_AA00001", "rand_DD00005", "rand_MM00007", "rand_EE00008"})
        # 8 = 7 + the default-body garment of the unlisted design EE00008 (D-021)
        self.assertEqual(self.stats["per_split"], {"train": 8, "val": 1, "test": 1, "body_heldout_unseen_design": 0,
                                                   "body_heldout_seen_design": 0})
        self.assertEqual({(d["design_id"], d["design_split"]) for d in self.splits["dropped"]
                          if d["reason"] == "random_body_of_eval_design"},
                         {("rand_BB00003", "val"), ("rand_CC00004", "test")})
        self.assertEqual(self.stats["n_dropped_by_rule"],
                         {"random_body_of_eval_design": 2})
        # only the default-body garment of the unlisted design is listed; its random body went to train
        self.assertEqual([(d["design_id"], d["body_id"]) for d in self.splits["not_in_official_split"]],
                         [("rand_EE00008", "neutral")])
        self.assertEqual(self.stats["n_not_in_official_split"], 1)
        self.assertEqual(self.stats["n_random_body_not_in_official_to_train"], 1)

    def test_quarantine_excluded_and_mismatch_kept(self):
        q = {(d["design_id"], d["body_id"] == "neutral"): d["reason"] for d in self.splits["quarantined"]}
        self.assertEqual(q, {("rand_QQ00006", True): "re-instantiated topology differs",
                             ("rand_QQ00006", False): "edge count differs"})
        self.assertEqual(self.stats["n_quarantined"], 2)
        self.assertNotIn("rand_QQ00006", {r["design_id"] for r in self.rows})
        mm = [r for r in self.rows if r["design_id"] == "rand_MM00007"]
        self.assertEqual(len(mm), 2)
        self.assertIn({"match": False, "topology_equal": True, "vertex_dev_p95_mm": 6.5},
                      [r["pattern"]["meta"].get("reinstantiation") for r in mm])

    def test_hygiene_zero_overlap(self):
        self.assertEqual(self.stats["leak_check"], [])
        self.assertEqual(self.stats["overlap"], {"design_overlap": 0, "body_overlap": 0})
        self.assertEqual(check_split_hygiene(self.rows), [])
        self.assertEqual(split_overlap(self.rows), {"design_overlap": 0, "body_overlap": 0})
        self.assertEqual(self.splits["mode"], "official_deleaked")

    def test_direct_harvest_matches_harvested_dir(self):
        # without harvested_dir nothing is quarantined (fake re-runs match), the rest is identical
        stats = build_shards(self.gcd, self.tmp / "shards_direct", {**self.cfg, "pygarment": "fake"})
        self.assertEqual(stats["n_quarantined"], 0)
        self.assertEqual(stats["per_split"], {"train": 8, "val": 1, "test": 2, "body_heldout_unseen_design": 0,
                                              "body_heldout_seen_design": 0})
        self.assertEqual(stats["n_dropped_by_rule"]["random_body_of_eval_design"], 3)   # + QQ random body
        self.assertEqual(stats["leak_check"], [])
        self.assertEqual(stats["overlap"], {"design_overlap": 0, "body_overlap": 0})

    def test_official_mode_needs_file(self):
        with self.assertRaises(ValueError):
            build_shards(self.gcd, self.tmp / "bad", {"mode": "official_deleaked"})
        with self.assertRaises(ValueError):
            build_shards(self.gcd, self.tmp / "bad", {"mode": "random"})

    def test_hash_mode_unchanged(self):
        cfg = {"harvested_dir": str(self.hdir), "fractions": {"train": 0.5, "val": 0.25, "test": 0.25}, "seed": 7}
        a = build_shards(self.gcd, self.tmp / "hash_default", cfg)
        b = build_shards(self.gcd, self.tmp / "hash_explicit", {**cfg, "mode": "hash"})
        self.assertEqual(a["mode"], "hash")
        self.assertEqual(a["per_split"], b["per_split"])
        self.assertEqual(a["n_quarantined"], 2)                   # D-009 applies in both modes
        self.assertEqual(a["leak_check"], [])
        splits = json.loads((self.tmp / "hash_default" / "splits.json").read_text())
        self.assertNotIn("removed", splits)
        # duplicated batches share the design id, so both land in the same hash split
        aa = {r["split"] for r in read_rows(self.tmp / "hash_default") if r["design_id"] == "rand_AA00001"}
        self.assertLessEqual(len(aa), 1)


if __name__ == "__main__":
    unittest.main()


class BatchKeyedOutputTest(OfficialSplitTest.__base__):
    """D-012: a design id shared by two batches yields two distinct harvest outputs, never an overwrite."""

    @classmethod
    def setUpClass(cls):
        OfficialSplitTest.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        OfficialSplitTest.tearDownClass.__func__(cls)

    def test_shared_id_two_files_and_no_ambiguity(self):
        lines = [json.loads(l) for l in (self.hdir / "harvest_index.jsonl").read_text().splitlines() if l.strip()]
        aa = [l for l in lines if l.get("design_id") == "rand_AA00001" and l.get("body_folder") == "default_body"]
        self.assertEqual({l["batch"] for l in aa}, {"garments_5000_0", "garments_5000_1"})
        self.assertEqual(len({l["id"] for l in aa}), 2)
        for l in aa:
            self.assertTrue(Path(l["pattern_path"]).exists())
            self.assertTrue(Path(l["pattern_path"]).name.startswith(l["batch"] + "__default_body__"))
        self.assertEqual(self.stats["n_dir_ambiguous"], 0)

    def test_existing_output_is_an_error_unless_overwrite(self):
        out = self.tmp / "again"
        harvest_directory(self.gcd, out, pygarment="fake")
        s = harvest_directory(self.gcd, out, pygarment="fake")
        self.assertEqual(s["n_errors"], s["n_garments"])
        s = harvest_directory(self.gcd, out, pygarment="fake", overwrite=True)
        self.assertEqual(s["n_errors"], 0)
