"""D-005 target types (grain / fold out of training targets) and D-002 perturbed geo2con input geometry."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sewable.core import Constraint, ConstraintGraph
from sewable.core.constraints import ALL_TYPES
from sewable.gen.data import (SPLITS, build_sft_jsonl, dry_run, filter_graph, perturb_cfg, perturb_pattern,
                              target_type_set)
from sewable.gen.grammar_check import check
from sewable.gen.metrics import constraint_pr
from sewable.gen.schema import constraints_text, geometry_text, text_to_pattern
from sewable.gen.synth_data import make_sample, synth_dataset
from sewable.gen.train import evaluate_generations, read_jsonl, target_of
from sewable.solver import residuals

ROOT = Path(__file__).resolve().parents[1]
SEAM_TYPES = ("seam_equal", "ease", "gather")


def _max_seam_residual(pattern, graph) -> float:
    ids = {c.id for c in graph.constraints if c.type in SEAM_TYPES}
    r = residuals(pattern, graph)
    return max(abs(v) for k, v in r.items() if k in ids)


def _types_in(target: str, geo=None) -> set:
    _, g, _ = text_to_pattern(target, geometry_text=geo)
    return {c.type for c in g.constraints}


class TargetTypesTest(unittest.TestCase):
    def test_default_excludes_grain_and_fold(self):
        t = target_type_set()
        self.assertNotIn("grain", t)
        self.assertNotIn("fold", t)
        self.assertEqual(len(t), len(ALL_TYPES) - 2)
        self.assertEqual(target_type_set({"exclude_types": []}), tuple(ALL_TYPES))
        self.assertEqual(target_type_set({"target_types": ["ease", "seam_equal", "grain"]}), ("seam_equal", "ease"))
        with self.assertRaises(ValueError):
            target_type_set({"exclude_types": ["grainline"]})

    def test_filter_graph_and_grammar_still_accepts_all(self):
        s = make_sample("bodice_half", 1)
        g = s["graph"]
        self.assertTrue(g.by_type("grain") and g.by_type("fold"))
        f = filter_graph(g, target_type_set())
        self.assertFalse(f.by_type("grain", "fold"))
        self.assertEqual(len(f.constraints), len(g.constraints) - len(g.by_type("grain", "fold")))
        self.assertTrue(g.by_type("grain"))          # the input graph is untouched
        # decoding still understands grain / fold (vocabulary unchanged, only targets drop them)
        full = constraints_text(s["pattern"], g)
        geo = geometry_text(s["pattern"], g)
        self.assertTrue(check(full, target="constraints")[0])
        self.assertTrue({"grain", "fold"} <= _types_in(full, geo))
        self.assertFalse({"grain", "fold"} & _types_in(constraints_text(s["pattern"], f), geo))

    def test_constraint_pr_restricted_to_target_types(self):
        gt = make_sample("bodice_half", 2)["graph"]
        pred = filter_graph(ConstraintGraph.from_json(gt.to_json()), target_type_set())
        pred.add(Constraint("grain", {"panel": "front", "dir": [1.0, 0.0]}, "predicted"))   # wrong grain
        full = constraint_pr(pred, gt)
        self.assertLess(full["recall"], 1.0)                     # gt grain / fold unmatched
        r = constraint_pr(pred, gt, types=target_type_set())
        self.assertEqual((r["precision"], r["recall"]), (1.0, 1.0))
        self.assertFalse({"grain", "fold"} & set(r["per_type"]))


class PerturbPatternTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = synth_dataset(24, seed=5)

    def test_breaks_length_ratio_shortcut(self):
        """D-002 verification: perturbed input geometry has seam residuals > 3 mm under solver.residuals."""
        clean, pert = [], []
        for s in self.samples:
            clean.append(_max_seam_residual(s["pattern"], s["graph"]))
            q, rec = perturb_pattern(s["pattern"], {"enabled": True}, s["id"])
            pert.append(_max_seam_residual(q, s["graph"]))
            self.assertGreaterEqual(len(rec["seam_errors"]), 1)
            for e in rec["seam_errors"]:
                self.assertTrue(2.0 <= abs(e["delta_mm"]) <= 10.0, e)
        pert = np.asarray(pert)
        self.assertLess(max(clean), 0.1)                     # ground truth is sewable
        self.assertGreater(pert.max(), 3.0)
        self.assertGreater(float(np.median(pert)), 3.0)
        self.assertGreaterEqual(float(np.mean(pert > 3.0)), 0.6)

    def test_seam_errors_alone_reach_lower_bound(self):
        for s in self.samples:
            q, _ = perturb_pattern(s["pattern"], {"vertex_noise_mm": 0, "seam_err_mm": [4, 10]}, s["id"])
            self.assertGreater(_max_seam_residual(q, s["graph"]), 3.0, s["id"])

    def test_vertex_noise_bounded_and_topology_kept(self):
        s = self.samples[1]
        q, rec = perturb_pattern(s["pattern"], {"p_stitch": 0.0, "min_stitches": 0, "vertex_noise_mm": 3.0},
                                 s["id"])
        self.assertEqual(rec["seam_errors"], [])
        for n, p in s["pattern"].panels.items():
            d = np.abs(q.panels[n].vertices - p.vertices)
            self.assertLessEqual(float(d.max()), 3.0 + 1e-9)
            self.assertGreater(float(d.max()), 0.0)
            self.assertEqual(q.panels[n].endpoints, p.endpoints)
            for e, (i, j) in zip(q.panels[n].edges, q.panels[n].endpoints):
                np.testing.assert_allclose(e.pts[0], q.panels[n].vertices[i])
                np.testing.assert_allclose(e.pts[-1], q.panels[n].vertices[j])
        self.assertEqual([(st.a, st.b) for st in q.stitches], [(st.a, st.b) for st in s["pattern"].stitches])

    def test_deterministic_and_input_untouched(self):
        s = self.samples[0]
        before = geometry_text(s["pattern"], s["graph"])
        q1, r1 = perturb_pattern(s["pattern"], {"seed": 7}, "x:geo2con")
        q2, r2 = perturb_pattern(s["pattern"], {"seed": 7}, "x:geo2con")
        q3, _ = perturb_pattern(s["pattern"], {"seed": 8}, "x:geo2con")
        self.assertEqual(geometry_text(s["pattern"], s["graph"]), before)
        self.assertEqual(r1, r2)
        self.assertEqual(geometry_text(q1, s["graph"]), geometry_text(q2, s["graph"]))
        self.assertNotEqual(geometry_text(q1, s["graph"]), geometry_text(q3, s["graph"]))
        json.dumps(r1)

    def test_cfg_normalisation(self):
        self.assertFalse(perturb_cfg(None)["enabled"])
        self.assertTrue(perturb_cfg(True)["enabled"])
        self.assertEqual(perturb_cfg({"seam_err_mm": [3, 5]})["seam_err_mm"], [3.0, 5.0])
        with self.assertRaises(ValueError):
            perturb_cfg({"seam_err_mm": [5, 3]})
        with self.assertRaises(ValueError):
            perturb_cfg({"noise": "laplace"})


class BuilderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="sewable_gen_tp_")
        cls.stats = dry_run(cls.tmp, n=16, seed=4, render=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _build(self, name, **cfg):
        c = {"tasks": {"geo2con": 1.0}, "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2}}
        c.update(cfg)
        st = build_sft_jsonl(os.path.join(self.tmp, "shards"), None, None, os.path.join(self.tmp, name, "sft.jsonl"),
                             c)
        rows = {r["id"]: r for s in SPLITS for r in read_jsonl(st["paths"][s])}
        return st, rows

    def test_dry_run_targets_have_no_grain_or_fold(self):
        self.assertGreater(sum(self.stats["excluded_target_constraints"].values()), 0)
        for s in SPLITS:
            for r in read_jsonl(self.stats["paths"][s]):
                geo = r.get("geometry_text") if r["target_format"] == "constraints" else None
                self.assertFalse({"grain", "fold"} & _types_in(target_of(r), geo), r["id"])
                self.assertEqual(r["meta"]["target_types"], list(target_type_set()))
                self.assertIsNone(r["meta"]["perturb_geometry"])

    def test_geometry_only_targets_have_stitches_but_no_constraints(self):
        # D-010 base arm: free-form target (panels + stitches), no constraint list
        st = build_sft_jsonl(os.path.join(self.tmp, "shards"), None, os.path.join(self.tmp, "captions.jsonl"),
                             os.path.join(self.tmp, "geo_only", "sft.jsonl"),
                             {"tasks": {"txt2pat": 1.0}, "target_format": "geometry_only",
                              "split_ratios": {"train": 0.6, "val": 0.2, "test": 0.2}})
        rows = {r["id"]: r for s in SPLITS for r in read_jsonl(st["paths"][s])}
        self.assertTrue(rows)
        for r in rows.values():
            self.assertEqual(r["target_format"], "geometry_only")
            t = json.loads(target_of(r))
            self.assertTrue(t["stitches"])
            self.assertFalse(t.get("constraints"))

    def test_exclude_none_keeps_grain(self):
        _, rows = self._build("all_types", exclude_types=[])
        self.assertTrue(any("grain" in _types_in(target_of(r), r["geometry_text"]) for r in rows.values()))

    def test_perturbation_changes_input_only(self):
        st0, off = self._build("clean")
        st1, on = self._build("pert", perturb_geometry={"enabled": True, "seed": 3})
        _, on2 = self._build("pert2", perturb_geometry={"enabled": True, "seed": 3})
        self.assertEqual(st0["perturbed_samples"], 0)
        self.assertEqual(st1["perturbed_samples"], len(on))
        self.assertEqual(set(off), set(on))
        n_diff = 0
        for k, r in on.items():
            self.assertEqual(target_of(r), target_of(off[k]))                     # targets unchanged
            n_diff += r["geometry_text"] != off[k]["geometry_text"]
            m = r["meta"]["perturb_geometry"]
            self.assertTrue(m["enabled"])
            self.assertEqual((m["seed"], m["seam_err_mm"], m["vertex_noise_mm"], m["p_stitch"]), (3, [2.0, 10.0],
                                                                                                  3.0, 0.5))
            self.assertGreaterEqual(len(m["seam_errors"]), 1)
            self.assertIsNone(off[k]["meta"]["perturb_geometry"])
            self.assertEqual(r["geometry_text"], on2[k]["geometry_text"])          # deterministic rebuild
            _, _, probs = text_to_pattern(target_of(r), geometry_text=r["geometry_text"])
            self.assertEqual(probs, [], k)                                         # refs still resolve
        self.assertEqual(n_diff, len(on))

    def test_off_leaves_input_identical_to_clean_geometry(self):
        from sewable.core.pattern import Pattern
        with open(os.path.join(self.tmp, "shards", "shard-00000.jsonl"), encoding="utf-8") as fh:
            shard = [json.loads(line) for line in fh]
        by_id = {d["id"]: d for d in shard}
        _, rows = self._build("off", perturb_geometry={"enabled": False, "seed": 9})
        for r in rows.values():
            d = by_id[r["garment_id"]]
            g = filter_graph(ConstraintGraph.from_json(d["constraints"]), target_type_set())
            self.assertEqual(r["geometry_text"], geometry_text(Pattern.from_json(d["pattern"]), g))

    def test_evaluate_generations_types(self):
        _, rows = self._build("eval")
        recs = list(rows.values())[:3]
        outs = []
        for r in recs:   # perfect output plus a spurious grain
            o = json.loads(target_of(r))
            o["constraints"].append(["grain", json.loads(r["geometry_text"])["panels"][0]["name"], [1, 0]])
            outs.append(json.dumps(o, separators=(",", ":")))
        self.assertLess(evaluate_generations(recs, outs, check_grammar=False)["constraint_precision"], 1.0)
        res = evaluate_generations(recs, outs, check_grammar=False, types=target_type_set())
        self.assertEqual((res["constraint_precision"], res["constraint_recall"]), (1.0, 1.0))

    def test_script_flags(self):
        out = os.path.join(self.tmp, "script")
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_sft_data.py"), "--shards",
                              os.path.join(self.tmp, "shards"), "--out", os.path.join(out, "sft.jsonl"),
                              "--perturb-geometry", "--perturb-seam-err", "3", "6", "--perturb-seed", "2",
                              "--exclude-types", "none"],
                             capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(res.returncode, 0, res.stderr)
        st = json.loads(res.stdout)
        self.assertGreater(st["perturbed_samples"], 0)
        self.assertEqual(st["target_types"], list(ALL_TYPES))
        rows = [r for s in SPLITS for r in read_jsonl(st["paths"][s])]
        m = rows[0]["meta"]["perturb_geometry"]
        self.assertEqual((m["seam_err_mm"], m["seed"]), ([3.0, 6.0], 2))

    def test_pilot_config_defaults_off(self):
        import yaml
        with open(ROOT / "configs" / "sft_qwen3vl_4b_pilot.yaml", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)["data_build"]
        self.assertFalse(perturb_cfg(cfg["perturb_geometry"])["enabled"])
        self.assertEqual(target_type_set(cfg), target_type_set())


if __name__ == "__main__":
    unittest.main()


class GcdIndexImagesTest(unittest.TestCase):
    """Images are taken from the exact GCD garment folder named in harvest_index.jsonl (front view first)."""

    def test_front_first_and_body_specific(self):
        import json
        import tempfile
        from pathlib import Path
        from sewable.gen.data import gcd_images_by_id
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rows = []
            for kind, sid in (("default_body", "rand_A__neutral"), ("random_body", "rand_A__b123")):
                g = d / kind / "rand_A"
                g.mkdir(parents=True)
                for view in ("back", "front"):
                    (g / f"rand_A_render_{view}.png").write_bytes(b"x")
                rows.append({"id": sid, "dir": str(g)})
            idx = d / "harvest_index.jsonl"
            idx.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            m = gcd_images_by_id(str(idx))
            self.assertEqual(set(m), {"rand_A__neutral", "rand_A__b123"})
            self.assertTrue(m["rand_A__neutral"][0].endswith("render_front.png"))
            self.assertIn("default_body", m["rand_A__neutral"][0])
            self.assertIn("random_body", m["rand_A__b123"][0])


class IntentUncertainTargetTest(unittest.TestCase):
    """D-013: relations the program declares only literally (no lineage for its proportional factor) are not targets."""

    def test_filter_drops_intent_uncertain(self):
        from sewable.core import Constraint, ConstraintGraph
        from sewable.gen.data import filter_graph, target_type_set
        g = ConstraintGraph()
        g.add(Constraint("seam_equal", {"a": ("p", 0), "b": ("q", 0)}, "harvested", id="h:0"))
        g.add(Constraint("seam_equal", {"a": ("p", 1), "b": ("q", 1)}, "harvested", id="h:1",
                         meta={"intent_uncertain": True, "program_mismatch_mm": 120.0}))
        f = filter_graph(g, target_type_set())
        self.assertEqual([c.id for c in f.constraints], ["h:0"])
        self.assertEqual(len(filter_graph(g, target_type_set(), drop_uncertain=False).constraints), 2)
