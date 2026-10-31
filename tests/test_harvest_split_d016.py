"""D-016: random-body garments train only, val/test neutral-body, body-held-out probe (official_deleaked mode)."""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from sewable.harvest.dataset import body_is_heldout, build_shards, check_split_hygiene, split_overlap
from sewable.harvest.reinstantiate import harvest_directory
from sewable.harvest.stub import NEUTRAL_BODY, FakePygarment, sample_body, sample_design

# held out at seed 0, frac 0.05: body_00013, body_00026, body_00153, body_00155 (not: body_00001/2/3)
# design id -> (kind, [batches], random body id or None for a hashed `b<sha1>` id, official split or None)
TREE = {
    "rand_TR00001": ("shirt", [0], "body_00001", "training"),             # random -> train
    "rand_TR00002": ("dart_skirt", [0], "body_00013", "training"),        # held-out body, train design -> dropped
    "rand_VA00003": ("gathered_skirt", [0], "body_00002", "validation"),  # random of eval design -> dropped
    "rand_TE00004": ("shirt", [0], "body_00026", "test"),                 # held-out body, eval design -> probe
    "rand_VA00005": ("dart_skirt", [0], "body_00153", "validation"),      # held-out body, eval design -> probe
    "rand_UN00006": ("gathered_skirt", [0], "body_00003", None),          # unlisted: random -> train
    "rand_UN00007": ("shirt", [0], "body_00155", None),                   # unlisted, held-out body -> dropped
    "rand_TR00008": ("dart_skirt", [0], "body_00001", "training"),        # body shared with TR00001 -> train
    "rand_TE00009": ("gathered_skirt", [0], "body_00001", "test"),        # same shared body, eval design -> dropped
    "rand_TR00010": ("shirt", [0], None, "training"),                     # old-harvest hashed body id
    "rand_XX00011": ("dart_skirt", [0, 1], "body_00026", "cross"),        # train in batch 0, test in 1 -> removed
}
OFFICIAL = {"training": [], "validation": [], "test": []}
for _did, (_k, _b, _body, _sp) in TREE.items():
    if _sp == "cross":
        OFFICIAL["training"].append(f"garments_5000_0/default_body/{_did}")
        OFFICIAL["test"].append(f"garments_5000_1/default_body/{_did}")
    elif _sp:
        OFFICIAL[_sp].append(f"garments_5000_0/default_body/{_did}")


def write_tree(root: Path) -> None:
    rng = np.random.default_rng(16)
    fake = FakePygarment()
    for did, (kind, batches, bid, _) in TREE.items():
        design = sample_design(kind, rng)
        for b in batches:
            rbody = sample_body(rng)
            for sub, body, ybody in (("default_body", dict(NEUTRAL_BODY), dict(NEUTRAL_BODY)),
                                     ("random_body", rbody, {**rbody, "body_id": bid} if bid else rbody)):
                gdir = root / f"garments_5000_{b}" / sub / did
                gdir.mkdir(parents=True, exist_ok=True)
                (gdir / f"{did}_specification.json").write_text(json.dumps(fake.build_spec(design, body, name=did)))
                (gdir / f"{did}_design_params.yaml").write_text(yaml.safe_dump({"design": design}, sort_keys=False))
                (gdir / f"{did}_body_measurements.yaml").write_text(yaml.safe_dump({"body": ybody}, sort_keys=False))


def read_rows(folder: Path):
    return [json.loads(r) for f in sorted(folder.glob("*.jsonl")) for r in f.read_text().splitlines()]


class D016SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="sewable_d016_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.gcd = cls.tmp / "gcd"
        write_tree(cls.gcd)
        cls.split_file = cls.tmp / "official.json"
        cls.split_file.write_text(json.dumps(OFFICIAL))
        cls.hdir = cls.tmp / "harvest"
        harvest_directory(cls.gcd, cls.hdir, pygarment="fake")
        cls.index = [json.loads(l) for l in (cls.hdir / "harvest_index.jsonl").read_text().splitlines() if l.strip()]
        cls.hashed = next(l["body_id"] for l in cls.index
                          if l["design_id"] == "rand_TR00010" and l["body_folder"] == "random_body")
        cls.cfg = {"mode": "official_deleaked", "official_split": str(cls.split_file), "shard_size": 2,
                   "harvested_dir": str(cls.hdir)}
        cls.out = cls.tmp / "out"
        cls.stats = build_shards(cls.gcd, cls.out, cls.cfg)
        cls.splits = json.loads((cls.out / "splits.json").read_text())
        cls.rows = read_rows(cls.out / "shards")
        cls.probe = read_rows(cls.out / "probe")

    def where(self, rows, did):
        return {(r["split"], r["body_id"] == "neutral") for r in rows if r["design_id"] == did}

    def test_fixture_body_ids(self):
        self.assertTrue(self.hashed.startswith("b") and len(self.hashed) == 13, self.hashed)
        self.assertEqual({l["body_id"] for l in self.index if l["design_id"] == "rand_TR00001"},
                         {"neutral", "body_00001"})

    def test_val_test_neutral_only(self):
        for r in self.rows:
            if r["split"] in ("val", "test"):
                self.assertEqual(r["body_id"], "neutral", r["id"])
        self.assertEqual({r["split"] for r in self.rows}, {"train", "val", "test"})

    def test_random_bodies_of_train_designs_train(self):
        for did in ("rand_TR00001", "rand_TR00008", "rand_UN00006"):
            self.assertIn(("train", False), self.where(self.rows, did), did)
        want = set() if body_is_heldout(self.hashed, 0.05, 0) else {("train", False)}
        self.assertEqual(self.where(self.rows, "rand_TR00010") - {("train", True)}, want)
        self.assertEqual(self.stats["n_random_body_not_in_official_to_train"], 2)    # UN00006, UN00007
        self.assertEqual([d["design_id"] for d in self.splits["not_in_official_split"]],
                         ["rand_UN00006", "rand_UN00007"])
        self.assertTrue(all(d["body_id"] == "neutral" for d in self.splits["not_in_official_split"]))
        # D-021: the listed unlisted default-body garments are trained on, flagged by split_source, never evaluated
        self.assertEqual({sp for sp, _ in self.where(self.rows, "rand_UN00006")}, {"train"})
        self.assertEqual({r["split_source"] for r in self.rows if r["design_id"].startswith("rand_UN")},
                         {"unlisted_design"})

    def test_random_bodies_of_eval_designs_dropped(self):
        drop = {d["design_id"]: d for d in self.splits["dropped"] if d["reason"] == "random_body_of_eval_design"}
        self.assertEqual(set(drop), {"rand_VA00003", "rand_TE00009"})
        self.assertEqual(drop["rand_TE00009"]["design_split"], "test")
        for did in ("rand_VA00003", "rand_TE00009", "rand_TE00004", "rand_VA00005"):
            self.assertFalse(any(r["design_id"] == did and r["split"] == "train" for r in self.rows), did)
        self.assertEqual(self.where(self.rows, "rand_VA00003"), {("val", True)})
        self.assertEqual(self.where(self.rows, "rand_TE00009"), {("test", True)})
        # body_00001 is shared by train and test designs: it stays in train only
        self.assertEqual({r["split"] for r in self.rows + self.probe if r["body_id"] == "body_00001"}, {"train"})

    def test_body_heldout_probe(self):
        held = ["body_00013", "body_00026", "body_00153", "body_00155"]
        self.assertEqual({r["body_id"] for r in self.rows if r["split"] == "train"} & set(held), set())
        self.assertEqual(sorted((r["design_id"], r["body_id"], r["split"]) for r in self.probe
                                if r["split"] == "body_heldout_unseen_design"),
                         [("rand_TE00004", "body_00026", "body_heldout_unseen_design"),
                          ("rand_VA00005", "body_00153", "body_heldout_unseen_design")])
        # D-023: held-out-body garments of train (or unlisted) designs form the seen-design probe, never train
        seen = sorted(r["design_id"] for r in self.probe if r["split"] == "body_heldout_seen_design")
        self.assertEqual(seen, ["rand_TR00002", "rand_UN00007"] + (["rand_TR00010"]
                                                                   if body_is_heldout(self.hashed, 0.05, 0) else []))
        self.assertFalse(any(d["reason"] == "body_heldout_train_design" for d in self.splits["dropped"]))
        bh = self.splits["body_heldout"]
        self.assertEqual(bh["heldout_bodies"], sorted(held + ([self.hashed] if body_is_heldout(self.hashed, 0.05, 0)
                                                               else [])))
        self.assertEqual((bh["frac"], bh["seed"], bh["n_samples"], bh["n_probe_bodies"]), (0.05, 0, 2, 2))
        self.assertEqual(bh["n_samples_seen_design"], len(seen))
        self.assertEqual(bh["n_random_bodies"], 8)        # body_00026 of the removed design is never reached
        self.assertEqual(self.stats["body_heldout"], bh)
        self.assertTrue(all(Path(p).parent.name == "probe" for p in self.stats["shards"] if "body_heldout" in p))
        self.assertFalse(list((self.out / "shards").glob("body_heldout*")))

    def test_counts(self):
        n_hashed_train = 0 if body_is_heldout(self.hashed, 0.05, 0) else 1
        # + 2: D-021 sends the default-body garments of the unlisted designs UN00006 / UN00007 to train
        self.assertEqual(self.stats["per_split"], {"train": 4 + 3 + n_hashed_train + 2, "val": 2, "test": 2,
                                                   "body_heldout_unseen_design": 2,
                                                   "body_heldout_seen_design": 3 - n_hashed_train})
        self.assertEqual(self.stats["n_dropped_by_rule"], {"random_body_of_eval_design": 2})
        self.assertEqual(self.splits["n_dropped_by_rule"], self.stats["n_dropped_by_rule"])
        self.assertEqual(self.stats["n_removed_garments"], 4)
        self.assertEqual(self.stats["per_split_bodies"]["val"], 1)

    def test_heldout_is_per_body_id(self):
        h = int(hashlib.sha1(b"0:body_00013").hexdigest()[:13], 16) / 16 ** 13
        self.assertTrue(h < 0.05 and body_is_heldout("body_00013", 0.05, 0))
        self.assertFalse(body_is_heldout("body_00001", 0.05, 0))
        self.assertEqual(sum(body_is_heldout(f"body_{i:05d}", 0.05, 0) for i in range(5000)), 256)
        # a sub-harvest with only some garments decides membership identically
        sub = self.tmp / "sub_harvest"
        sub.mkdir()
        keep = [l for l in self.index if l.get("body_id") in ("body_00026", "body_00001", "neutral")
                and l["design_id"] in ("rand_TE00004", "rand_TE00009", "rand_TR00001")]
        (sub / "harvest_index.jsonl").write_text("".join(json.dumps(l) + "\n" for l in keep))
        st = build_shards(self.gcd, self.tmp / "sub_out", {**self.cfg, "harvested_dir": str(sub)})
        self.assertEqual(st["body_heldout"]["heldout_bodies"], ["body_00026"])
        self.assertEqual(st["per_split"], {"train": 2, "val": 0, "test": 2, "body_heldout_unseen_design": 1,
                                           "body_heldout_seen_design": 0})
        self.assertEqual(st["leak_check"], [])

    def test_frac_zero_disables_probe(self):
        st = build_shards(self.gcd, self.tmp / "noprobe", {**self.cfg, "body_heldout_frac": 0.0})
        self.assertEqual(st["per_split"]["body_heldout_unseen_design"], 0)
        self.assertEqual(st["per_split"]["body_heldout_seen_design"], 0)
        self.assertEqual(st["body_heldout"]["n_heldout_bodies"], 0)
        self.assertEqual(st["n_dropped_by_rule"], {"random_body_of_eval_design": 4})
        self.assertEqual(st["per_split"]["train"], 4 + 6 + 2)              # + 2 unlisted default-body (D-021)
        self.assertEqual(st["leak_check"], [])

    def test_hygiene_zero_overlap(self):
        allrows = self.rows + self.probe
        self.assertEqual(self.stats["leak_check"], [])
        self.assertEqual(self.splits["leak_check"], [])
        self.assertEqual(self.stats["overlap"], {"design_overlap": 0, "body_overlap": 0})
        self.assertEqual(split_overlap(allrows), {"design_overlap": 0, "body_overlap": 0})
        ev = {did for did, v in TREE.items() if v[3] in ("validation", "test")}
        self.assertEqual(check_split_hygiene(allrows, eval_designs=ev, neutral_eval=True), [])

    def test_hygiene_catches_d016_leaks(self):
        base = self.rows + self.probe
        ev = {"rand_VA00003"}
        # random body of an eval design in train, even without any val garment of it
        leak = [{"id": "x", "design_id": "rand_VA00003", "body_id": "body_00002", "split": "train"}]
        self.assertIn("random-body garment x of eval design rand_VA00003 in train",
                      check_split_hygiene(leak, eval_designs=ev))
        # probe body or probe design in train
        probs = check_split_hygiene(base + [{"id": "y", "design_id": "rand_TR00001", "body_id": "body_00026",
                                             "split": "train"}])
        self.assertEqual(probs, ["body body_00026 in train and body_heldout_unseen_design"])
        probs = check_split_hygiene(base + [{"id": "z", "design_id": "rand_TE00004", "body_id": "neutral",
                                             "split": "train"}])
        self.assertIn("design rand_TE00004 in train and test and body_heldout_unseen_design", probs)
        # a seen-design probe body in train is a leak; its design in train is not (D-023)
        seen_body = next(r["body_id"] for r in self.probe if r["split"] == "body_heldout_seen_design")
        probs = check_split_hygiene(base + [{"id": "s", "design_id": "rand_TR00001", "body_id": seen_body,
                                             "split": "train"}])
        self.assertEqual(probs, [f"body {seen_body} in train and body_heldout_seen_design"])
        self.assertEqual(split_overlap(base + [{"id": "z", "design_id": "rand_TE00004", "body_id": "neutral",
                                                "split": "train"}])["design_overlap"], 1)
        # a non-neutral body in test
        probs = check_split_hygiene([{"id": "w", "design_id": "d", "body_id": "body_00002", "split": "test"}],
                                    neutral_eval=True)
        self.assertEqual(probs, ["non-shared body body_00002 in test (w)"])

    def test_hash_mode_unchanged(self):
        cfg = {"harvested_dir": str(self.hdir), "fractions": {"train": 0.5, "val": 0.25, "test": 0.25}, "seed": 7}
        st = build_shards(self.gcd, self.tmp / "hash", cfg)
        self.assertEqual(set(st["per_split"]), {"train", "val", "test"})
        self.assertIsNone(st["body_heldout"])
        self.assertEqual(st["n_dropped_by_rule"], {})
        self.assertEqual(st["leak_check"], [])
        self.assertFalse((self.tmp / "hash" / "probe").exists())
        splits = json.loads((self.tmp / "hash" / "splits.json").read_text())
        self.assertNotIn("body_heldout", splits)


if __name__ == "__main__":
    unittest.main()


class MultiHarvestDirTest(unittest.TestCase):
    """build_shards reads several harvest runs (one per batch) as one source."""

    def test_list_equals_single(self):
        import shutil
        import tempfile
        from sewable.harvest.dataset import build_shards
        from sewable.harvest.reinstantiate import harvest_directory
        from sewable.harvest.stub import write_fake_gcd
        tmp = Path(tempfile.mkdtemp(prefix="sewable_multi_"))
        try:
            write_fake_gcd(tmp / "gcd", n_designs=6, n_random_bodies=2, seed=0)
            h = harvest_directory(tmp / "gcd", tmp / "h_all", pygarment="fake")
            self.assertEqual(h["n_errors"], 0)
            one = build_shards(tmp / "gcd", tmp / "s1", {"harvested_dir": str(tmp / "h_all")})
            two = build_shards(tmp / "gcd", tmp / "s2", {"harvested_dir": [str(tmp / "h_all")]})
            self.assertEqual(one["per_split"], two["per_split"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
