import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sewable.gen.schema import constraints_text, geometry_text, pattern_to_text
from sewable.gen.synth_data import make_sample

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_XGR = importlib.util.find_spec("xgrammar") is not None


def _has_solver():
    try:
        from sewable.solver import residuals, solve  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class ImportGuardTest(unittest.TestCase):
    def test_modules_import_without_ml_stack(self):
        for m in ("sewable.gen", "sewable.gen.train", "sewable.gen.infer", "sewable.gen.data",
                  "sewable.gen.metrics", "sewable.gen.grammar_check"):
            importlib.import_module(m)

    @unittest.skipIf(HAS_TORCH, "torch installed: the guard is not exercised")
    def test_clear_error_without_torch(self):
        from sewable.gen import train
        with self.assertRaises(ImportError) as cm:
            train.load_model(train.load_config())
        self.assertIn("sewable[ml]", str(cm.exception))
        with self.assertRaises(ImportError):
            train.main({"data": {"train": "nonexistent.jsonl"}})

    @unittest.skipIf(HAS_XGR, "xgrammar installed")
    def test_xgrammar_processor_absent(self):
        from sewable.gen.infer import xgrammar_logits_processor
        self.assertIsNone(xgrammar_logits_processor(None, None))


class TrainHelpersTest(unittest.TestCase):
    def test_assistant_label_mask(self):
        from sewable.gen.train import IGNORE_INDEX, assistant_label_mask
        S, E = [90, 91], [99]
        ids = [1, 2, 90, 91, 5, 6, 99, 3, 90, 91, 7, 99, 0, 0]
        lab = assistant_label_mask(ids, S, E)
        I = IGNORE_INDEX
        self.assertEqual(lab, [I, I, I, I, 5, 6, 99, I, I, I, 7, 99, I, I])
        self.assertEqual(assistant_label_mask([1, 90, 91, 4, 4], S, E), [I, I, I, 4, 4])   # truncated span
        self.assertEqual(assistant_label_mask([1, 2, 3], S, E), [I, I, I])

    def test_config_and_plan(self):
        from sewable.gen.train import load_config, training_plan
        c = load_config(str(ROOT / "configs" / "sft_qwen3vl_4b_pilot.yaml"))
        self.assertEqual(c["model"]["id"], "Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(c["data"]["tasks"], ["geo2con"])
        self.assertTrue(c["lora"]["enabled"])
        self.assertIn("lr_scheduler", c["train"])                     # defaults merged
        c8 = load_config(str(ROOT / "configs" / "sft_qwen3vl_8b.yaml"))
        plan = training_plan(c8, n_train=115_000, world_size=8)
        self.assertEqual(plan["global_batch"], 64)
        self.assertEqual(plan["steps"], 2 * 1797)

    def test_evaluate_generations(self):
        from sewable.gen.data import build_messages
        from sewable.gen.train import evaluate_generations
        recs, outs = [], []
        for fam, seed in (("bodice_half", 0), ("dart_skirt", 1)):
            s = make_sample(fam, seed)
            full = pattern_to_text(s["pattern"], s["graph"])
            recs.append({"target_format": "full", "messages": build_messages("txt2pat", caption="x", target=full)})
            outs.append(full)
            geo, con = geometry_text(s["pattern"], s["graph"]), constraints_text(s["pattern"], s["graph"])
            recs.append({"target_format": "constraints", "geometry_text": geo,
                         "messages": build_messages("geo2con", geometry=geo, target=con)})
            outs.append(con)
        r = evaluate_generations(recs, outs)
        self.assertEqual((r["constraint_precision"], r["constraint_recall"]), (1.0, 1.0))
        self.assertEqual((r["grammar_ok_rate"], r["reject_rate"]), (1.0, 0.0))
        bad = evaluate_generations(recs, ["", outs[1][: len(outs[1]) // 2], outs[2], "{}"])
        self.assertLess(bad["constraint_recall"], 1.0)
        self.assertGreater(bad["reject_rate"], 0.0)


class InferReplayTest(unittest.TestCase):
    def setUp(self):
        self.s = make_sample("bodice_full", 2)
        self.text = pattern_to_text(self.s["pattern"], self.s["graph"], compact_mirror=True)

    def test_replay_generate_without_solver(self):
        from sewable.gen.infer import generate
        p, g, info = generate(text="a top", cfg={"backend": "replay", "raw_output": self.text, "solve": False})
        self.assertEqual(len(p.panels), 6)
        self.assertEqual(g.summary(), self.s["graph"].summary())
        self.assertTrue(info["grammar_ok"])
        self.assertEqual(info["solver"]["status"], "skipped")
        self.assertEqual(info["task"], "txt2pat")

    def test_replay_with_solver_late_import(self):
        from sewable.gen.infer import generate
        p, g, info = generate(image="unused.png", cfg={"backend": "replay", "raw_output": self.text, "solve": True})
        self.assertIn(info["solver"]["status"], ("unavailable", "converged", "not_converged", "error"))
        self.assertEqual(info["task"], "img2pat")

    @unittest.skipUnless(_has_solver(), "sewable.solver not importable")
    def test_synthetic_graphs_are_consistent_and_solve(self):
        from sewable.gen.infer import generate
        from sewable.gen.synth_data import FAMILIES
        from sewable.solver import residuals
        for fam in FAMILIES:
            for seed in range(3):
                s = make_sample(fam, seed)
                r = residuals(s["pattern"], s["graph"])
                self.assertLess(max(abs(v) for v in r.values()), 0.1, (fam, seed, r))
                text = pattern_to_text(s["pattern"], s["graph"], compact_mirror=True)
                p, g, info = generate(text="x", cfg={"backend": "replay", "raw_output": text, "solve": True})
                self.assertEqual(info["solver"]["status"], "converged", (fam, seed, info["solver"]))
                self.assertLess(info["solver"]["max_residual_mm"], 0.1)

    def test_replay_geo2con_and_garbage(self):
        from sewable.gen.infer import generate
        geo = geometry_text(self.s["pattern"], self.s["graph"])
        con = constraints_text(self.s["pattern"], self.s["graph"])
        p, g, info = generate(geometry_text=geo, cfg={"backend": "replay", "raw_output": con, "solve": False})
        self.assertEqual(info["task"], "geo2con")
        self.assertEqual(g.summary(), self.s["graph"].summary())
        p, g, info = generate(text="x", cfg={"backend": "replay", "raw_output": "sorry", "solve": True})
        self.assertTrue(info["rejected"])
        self.assertFalse(info["grammar_ok"])
        self.assertEqual(info["solver"]["status"], "skipped")

    def test_script_replay(self):
        tmp = tempfile.mkdtemp(prefix="sewable_infer_")
        try:
            raw = os.path.join(tmp, "raw.txt")
            Path(raw).write_text(self.text)
            res = subprocess.run([sys.executable, str(ROOT / "scripts" / "infer.py"), "--replay", raw, "--no-solve",
                                  "--out", tmp, "--name", "g"], capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(res.returncode, 0, res.stderr)
            from sewable.core import ConstraintGraph, Pattern
            self.assertEqual(len(Pattern.load(os.path.join(tmp, "g.pattern.json")).panels), 6)
            ConstraintGraph.load(os.path.join(tmp, "g.constraints.json"))
            self.assertIn("solver", json.loads(Path(tmp, "g.info.json").read_text()))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
