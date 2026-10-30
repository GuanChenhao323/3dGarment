import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

from sewable.eval import protocols as P
from sewable.eval.fixtures import clean_bodice, write_fixture

ROOT = Path(__file__).resolve().parents[1]


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class E0SpikeTest(_Tmp):
    def test_synthetic_end_to_end(self):
        r = P.run_e0_spike({"synthetic": True, "out_dir": str(self.d / "e0"), "harvest": {"n": 9}, "gt": {"n": 9},
                            "gates": {"gt_min_patterns": 9}})
        out = Path(r["out_dir"])
        for f in ("seam_census.csv", "census_summary.json", "constraint_stats.json", "gates.json", "summary.md",
                  "harvest_per_pattern.csv", "family_a_table.csv", "gt_projected.csv"):
            self.assertTrue((out / f).exists(), f)
        cs = r["constraint_stats"]
        self.assertEqual(cs["seam_coverage"], 1.0)
        self.assertEqual(cs["self_consistency_rate"], 1.0)
        self.assertIn("seam_equal", cs["type_counts"])
        self.assertIn("gather", cs["type_counts"])
        self.assertEqual(r["census"]["ground_truth"]["frac_plain_gt_3mm"], 0.0)
        self.assertGreaterEqual(r["census"]["freeform_synthetic_sigma3"]["frac_plain_gt_3mm"], 0.10)
        self.assertEqual(r["gates"]["seam_census"]["status"], "go")
        self.assertEqual(r["gates"]["harvest_seam_coverage"]["status"], "go")
        self.assertEqual(r["gates"]["pilot_recall"]["status"], "unknown")
        self.assertEqual(r["gates"]["overall"], "incomplete")
        with (out / "seam_census.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue({"ground_truth", "freeform_synthetic_sigma3"} <= {x["source"] for x in rows})
        self.assertIn("go/no-go", (out / "summary.md").read_text())

    def test_real_mode_with_baseline_dirs_and_pilot(self):
        gt_dir, arm_dir = self.d / "gt", self.d / "arm"
        gt_dir.mkdir()
        p = clean_bodice()
        p.name = "s1"
        write_fixture("gcd", p, gt_dir)
        from sewable.core.synth import inject_seam_error
        q = inject_seam_error(p, 0, 6.0)
        q.name = "s1"
        write_fixture("aipparel", q, arm_dir)
        from sewable.core import seam_relations_from_stitches
        hdir = self.d / "harvest"
        hdir.mkdir()
        p.save(hdir / "s1.pattern.json")
        seam_relations_from_stitches(p, provenance="harvested").save(hdir / "s1.constraints.json")
        # D-007: the census GT is the stored geometry with harvested intent (pattern + graph pairs)
        r = P.run_e0_spike({"out_dir": str(self.d / "e0"), "harvest": {"source": {"dir": str(hdir), "loader": "ours"}},
                            "pilot": {"pred": {"dir": str(hdir), "loader": "ours"}, "gt": {"dir": str(hdir), "loader": "ours"}},
                            "gt": {"dir": str(hdir), "loader": "ours"}, "gates": {"gt_min_patterns": 1},
                            "arms": [{"name": "aipparel", "dir": str(arm_dir), "loader": "aipparel"},
                                     {"name": "missing", "dir": str(self.d / "nope"), "loader": "sewformer"}]})
        self.assertEqual(r["pilot"]["recall"], 1.0)
        self.assertEqual(r["census"]["aipparel"]["frac_plain_gt_3mm"], 0.4)   # side seam + armhole share the moved vertex
        # D-003: intent transferred from the harvested GT seam; the same two seams fail
        self.assertEqual(r["census"]["aipparel"]["frac_fail_transferred"], 0.4)
        self.assertEqual(r["census"]["aipparel"]["frac_unverifiable"], 0.0)
        self.assertEqual(r["gates"]["seam_census"]["status"], "go")
        # D-002: this GT has no ease/gather/mirror/dart/dimension, so the macro half of the pilot gate cannot be judged
        self.assertEqual(r["gates"]["pilot_recall"]["status"], "unknown")
        self.assertEqual(r["gates"]["overall"], "incomplete")
        self.assertTrue(any("not found" in m for m in r["messages"]))

    def test_d001_coverage_counts_harvested_only(self):
        r = P.run_e0_spike({"synthetic": True, "out_dir": str(self.d / "e0n"), "harvest": {"n": 6, "synthetic_backend": "none"},
                            "gt": {"n": 3}})
        cs = r["constraint_stats"]
        self.assertEqual(cs["seam_coverage_harvested"], 0.0)
        self.assertEqual(cs["seam_coverage_any"], 1.0)
        self.assertEqual(r["gates"]["harvest_seam_coverage"]["status"], "no-go")
        r = P.run_e0_spike({"synthetic": True, "out_dir": str(self.d / "e0f"), "harvest": {"n": 6, "synthetic_backend": "fake"},
                            "gt": {"n": 3}})
        cs = r["constraint_stats"]
        self.assertGreaterEqual(cs["seam_coverage_harvested"], 0.9)
        self.assertEqual(set(cs["type_provenance_counts"]["ease"]), {"harvested"})
        self.assertGreater(cs["sleeve_cap"]["n"], 0)
        self.assertTrue((Path(r["out_dir"]) / "sleeve_cap_residuals.csv").exists())

    def test_d002_double_gate_trivial_floor_and_perturbed(self):
        items = P._synthetic_harvest(6, "fake")
        hdir, weak = self.d / "h", self.d / "weak"
        hdir.mkdir()
        weak.mkdir()
        from sewable.core import ConstraintGraph
        for it in items:
            it["pattern"].save(hdir / f"{it['id']}.pattern.json")
            it["graph"].save(hdir / f"{it['id']}.constraints.json")
            it["pattern"].save(weak / f"{it['id']}.pattern.json")
            seams = ConstraintGraph()      # a predictor that only gets the plain seams right
            for c in it["graph"].constraints:
                if c.type == "seam_equal":
                    seams.add(c)
            seams.save(weak / f"{it['id']}.constraints.json")
        base = {"harvest": {"source": {"dir": str(hdir), "loader": "ours"}}, "gt": {"spec_dir": str(self.d / "none")}}
        r = P.run_e0_spike({**base, "out_dir": str(self.d / "a"),
                            "pilot": {"pred": {"dir": str(hdir)}, "gt": {"dir": str(hdir)}}})
        g = r["gates"]["pilot_recall"]
        self.assertEqual(g["status"], "go")
        self.assertEqual(g["macro_recall"], 1.0)
        self.assertLess(g["trivial_floor_recall"], g["value"])     # all-seam_equal floor misses ease/gather/mirror/...
        r = P.run_e0_spike({**base, "out_dir": str(self.d / "b"),
                            "pilot": {"pred": {"dir": str(hdir)}, "gt": {"dir": str(hdir)}, "perturbed_pred": {"dir": str(weak)}}})
        self.assertEqual(r["gates"]["pilot_recall"]["status"], "weak-go")
        r = P.run_e0_spike({**base, "out_dir": str(self.d / "c"), "pilot": {"pred": {"dir": str(weak)}, "gt": {"dir": str(hdir)}}})
        self.assertEqual(r["gates"]["pilot_recall"]["status"], "no-go")     # micro may pass, five-type macro fails

    def test_missing_pilot_predictions_is_unknown_not_nogo(self):
        r = P.run_e0_spike({"out_dir": str(self.d / "e0"), "pilot": {"pred": {"dir": str(self.d / "x")}, "gt": {"dir": str(self.d / "y")}},
                            "gt": {"spec_dir": str(self.d / "z")}})
        self.assertEqual(r["gates"]["pilot_recall"]["status"], "unknown")
        self.assertNotEqual(r["gates"]["overall"], "no-go")


class E1Test(_Tmp):
    def test_synthetic(self):
        r = P.run_e1({"synthetic": {"n": 6}, "out_dir": str(self.d / "e1")})
        out = Path(r["out_dir"])
        for f in ("per_sample.csv", "arms.csv", "pareto.png", "strata_category.csv", "strata_panels.csv", "summary.md"):
            self.assertTrue((out / f).exists(), f)
        arms = {a["arm"]: a for a in r["arms"]}
        self.assertEqual(arms["ours"]["fidelity"], 1.0)
        self.assertEqual(arms["ours"]["t2_rate"], 1.0)
        self.assertLess(arms["base"]["fidelity"], 1.0)
        self.assertEqual(r["primary"]["n_pairs"], 6)
        self.assertGreater(r["primary"]["n10"], 0)

    def test_missing_data_degrades(self):
        r = P.run_e1({"out_dir": str(self.d / "e1"), "gt": {"jsonl": str(self.d / "none.jsonl")},
                      "arms": [{"name": "ours", "dir": str(self.d / "none"), "loader": "ours"}]})
        self.assertTrue(any("not found" in m for m in r["messages"]))
        self.assertIsNone(r["primary"])


class OtherProtocolsTest(_Tmp):
    def test_e2_e3_run_or_skip(self):
        for fn, name in ((P.run_e2_editing, "e2"), (P.run_e3_solver, "e3")):
            r = fn({"synthetic": True, "out_dir": str(self.d / name), "n_edits": 6})
            self.assertTrue((Path(r["out_dir"]) / "summary.md").exists())
            self.assertIn("messages", r)

    def test_e3_b0_is_unrepaired(self):
        r = P.run_e3_solver({"synthetic": True, "out_dir": str(self.d / "e3"), "methods": ["B0"]})
        b0 = next(x for x in r["summary"] if x["method"] == "B0")
        self.assertEqual(b0["joint_pass"], 0.0)
        self.assertEqual(b0["max_move_mm"], 0.0)

    def test_e4_synthetic(self):
        r = P.run_e4_reliability({"synthetic": {"n": 60}, "out_dir": str(self.d / "e4"), "triage": {"n": 40}})
        out = Path(r["out_dir"])
        for f in ("ssr_sweep.csv", "reliability.json", "preregistration.md", "triage_form.csv", "triage_key_sealed.csv"):
            self.assertTrue((out / f).exists(), f)
        self.assertIn("simA", r["test_retest"])
        rel = json.loads((out / "reliability.json").read_text())
        self.assertIn("simA|simC", rel["cross_simulator"]["pairs"])
        self.assertLessEqual(r["n_triage"], 40)
        with (out / "triage_form.csv").open() as f:
            self.assertNotIn("_cell_spr", f.readline())  # the form is blinded to the cell

    def test_e4_without_data_writes_prereg(self):
        r = P.run_e4_reliability({"out_dir": str(self.d / "e4"), "diagnostics": {"simA": [str(self.d / "x.jsonl")]}})
        self.assertTrue((Path(r["out_dir"]) / "preregistration.md").exists())
        self.assertTrue(any("not found" in m for m in r["messages"]))

    def test_e5_forms_and_analysis(self):
        r = P.run_e5_forms({"out_dir": str(self.d / "e5")})
        out = Path(r["out_dir"])
        for f in ("randomisation.csv", "blinding_key_SEALED.json", "blinding_log.csv", "crf_seams.csv",
                  "seam_predictions_SEALED.csv", "expert_form.csv", "expert_key_SEALED.json", "codebook.md", "analyse_e5.py"):
            self.assertTrue((out / f).exists(), f)
        self.assertEqual(r["n_garments"], 8)
        self.assertGreaterEqual(r["n_seams"], 150)
        self.assertEqual(r["n_expert_rows"], 150 * 3 * 9)
        key = json.loads((out / "blinding_key_SEALED.json").read_text())["key"]
        with (out / "randomisation.csv").open() as f:
            rand = list(csv.DictReader(f))
        for t in ("TA", "TB"):  # balanced: each tailor sews every design once, two garments per arm
            mine = [x for x in rand if x["tailor"] == t]
            self.assertEqual(sorted(x["design"] for x in mine), ["D1", "D2", "D3", "D4"])
            self.assertEqual(sorted(key[x["garment_code"]] for x in mine), ["base", "base", "ours", "ours"])
        with (out / "crf_seams.csv").open() as f:
            header = f.readline()
        self.assertNotIn("arm", header.split(","))
        # fill the CRF with a synthetic outcome (ours needs fewer interventions) and run the analysis (fallback path)
        rng = random.Random(0)
        with (out / "crf_seams.csv").open() as f:
            crf = list(csv.DictReader(f))
        for row in crf:
            ours = key[row["garment_code"]] == "ours"
            row["intervention_code"] = str(0 if rng.random() < (0.85 if ours else 0.45) else 2)
        res = P.analyse_e5(crf, out / "blinding_key_SEALED.json", out / "seam_predictions_SEALED.csv", out / "randomisation.csv",
                           n_boot=50)
        self.assertEqual(res["n_seams"], len(crf))
        self.assertEqual(res["n_garments"], 8)
        self.assertLess(res["arm_effect"]["coef"], 0.0)  # treatment lowers the odds of an intervention


class ConfigTest(unittest.TestCase):
    def test_yaml_configs_load(self):
        for k in range(6):
            c = P.load_config(ROOT / "configs" / f"eval_e{k}.yaml")
            self.assertIn("out_dir", c)


if __name__ == "__main__":
    unittest.main()
