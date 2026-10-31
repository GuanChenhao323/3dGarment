"""D-007 in the E0 spike: relative census gate, GT-projected arm, harvest freeze criteria, census sample ids."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from sewable.core import seam_relations_from_stitches
from sewable.core.synth import inject_seam_error
from sewable.eval import protocols as P
from sewable.eval.fixtures import clean_bodice, write_fixture
from sewable.eval.sewability import relation_residual

try:
    import sewable.solver  # noqa: F401
    HAVE_SOLVER = True
except Exception:  # noqa: BLE001
    HAVE_SOLVER = False


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class RelativeCensusGateTest(_Tmp):
    """GT = perturbed bodice with the clean harvested graph (2 of 5 seams fail by declared intent, 0.4); the free-form
    arm is the same geometry, so its transferred-intent fail fraction is 0.4 as well."""

    def _run(self, name, **gates):
        p = clean_bodice()
        p.name = "s1"
        q = inject_seam_error(p, 0, 6.0)
        q.name = "s1"
        hdir, arm = self.d / f"h_{name}", self.d / f"arm_{name}"
        hdir.mkdir()
        q.save(hdir / "s1.pattern.json")
        seam_relations_from_stitches(p, provenance="harvested").save(hdir / "s1.constraints.json")
        write_fixture("aipparel", q, arm)
        return P.run_e0_spike({"out_dir": str(self.d / name), "harvest": {"source": {"dir": str(hdir)}},
                               "gt": {"dir": str(hdir), "loader": "ours"},
                               "arms": [{"name": "aipparel", "dir": str(arm), "loader": "aipparel"}],
                               "gt_projected": {"enabled": False}, "gates": gates})

    def test_go_nogo_unknown(self):
        r = self._run("nogo", gt_min_patterns=1)
        g = r["gates"]["seam_census"]
        self.assertAlmostEqual(r["census"]["ground_truth"]["frac_fail_declared"], 0.4)
        self.assertAlmostEqual(g["freeform_frac_fail_transferred"]["aipparel"], 0.4)
        self.assertEqual(g["status"], "no-go")                 # 0.4 < 3 x 0.4
        self.assertAlmostEqual(g["required_freeform_value"], 1.2)
        self.assertTrue(g["gt_exceeds_reported_max"])          # GT plain > 3 mm 0.4 >= 0.02: reported, not the no-go cause
        self.assertIn("3 x the GT fail fraction", json.loads((Path(r["out_dir"]) / "gates.json").read_text())["seam_census"]["rule"])
        r = self._run("go", gt_min_patterns=1, freeform_vs_gt_ratio=1.0)
        self.assertEqual(r["gates"]["seam_census"]["status"], "go")
        self.assertEqual(r["gates"]["seam_census"]["passing_arms"], ["aipparel"])
        r = self._run("unknown", freeform_vs_gt_ratio=1.0)     # default gt_min_patterns 2000 > 1 GT pattern
        self.assertEqual(r["gates"]["seam_census"]["status"], "unknown")
        self.assertIn("gt_min_patterns", r["gates"]["seam_census"]["note"])
        self.assertNotEqual(r["gates"]["overall"], "no-go")

    def test_synthetic_default_is_unknown(self):
        r = P.run_e0_spike({"synthetic": True, "out_dir": str(self.d / "s"), "harvest": {"n": 3}, "gt": {"n": 3}})
        self.assertEqual(r["gates"]["seam_census"]["status"], "unknown")


@unittest.skipUnless(HAVE_SOLVER, "sewable.solver not importable")
class GTProjectedArmTest(_Tmp):
    def test_synthetic_projected_arm(self):
        r = P.run_e0_spike({"synthetic": True, "out_dir": str(self.d / "e0"), "harvest": {"n": 3}, "gt": {"n": 4},
                            "gt_projected": {"limit": 3}})
        pr = r["gt_projected"]
        self.assertEqual(pr["n"], 3)
        self.assertEqual(pr["acceptance_rate"], 1.0)
        self.assertEqual(pr["frac_fail_declared"], 0.0)
        self.assertTrue(pr["report_only"])
        self.assertIn("median_of_median_mm", pr["displacement"])
        out = Path(r["out_dir"])
        self.assertIn("gt_projected", json.loads((out / "census_summary.json").read_text()))
        with (out / "gt_projected.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3)
        self.assertNotIn("gt_projected", r["gates"]["seam_census"]["freeform_frac_fail_transferred"])

    def test_projection_repairs_family_a_gt(self):
        p = clean_bodice()
        q = inject_seam_error(p, 0, 2.5)
        hdir = self.d / "h"
        hdir.mkdir()
        q.save(hdir / "s1.pattern.json")
        seam_relations_from_stitches(p, provenance="harvested").save(hdir / "s1.constraints.json")
        r = P.run_e0_spike({"out_dir": str(self.d / "e0"), "gt": {"dir": str(hdir), "loader": "ours"}})
        pr = r["gt_projected"]
        self.assertEqual(pr["n_accepted"], 1)
        self.assertEqual(pr["frac_fail_declared"], 0.0)
        self.assertEqual(pr["dL_max_mm"] < 0.1, True)
        self.assertGreater(pr["displacement"]["max_mm"], 0.1)


class FreezeCriteriaTest(unittest.TestCase):
    def _item(self, sid, match, design="FittedShirt"):
        p = clean_bodice()
        g = seam_relations_from_stitches(p, provenance="harvested")
        q = inject_seam_error(p, 0, 6.0)          # residuals: c:0 6.0, c:2 ~5.0, others 0
        q.meta["design"] = {"meta": {"upper": {"v": design}, "wb": {"v": None}, "bottom": {"v": "SkirtCircle"}}}
        g.meta["reinstantiation"] = {"match": match, "topology_equal": True, "vertex_dev_p95_mm": 0.0, "max_vertex_dev_mm": 0.0}
        # program mismatch: both residual seams warned (6 mm), one clean seam at 1 mm (warned at 0.5 only),
        # one clean seam without program info, one clean seam at 0.1 mm
        mism = {"c:0": 6.0, "c:1": -1.0, "c:2": -5.0, "c:3": None, "c:4": 0.1}
        for c in g.constraints:
            if mism[c.id] is not None:
                c.meta["program_mismatch_mm"] = mism[c.id]
                c.meta["program_warning"] = abs(mism[c.id]) > 3.0
        return {"id": sid, "pattern": q, "graph": g, "meta": {}, "error": None}

    def test_warning_coincidence_and_family_table(self):
        # D-017 point 3: like-for-like coincidence per stitching rule (our stored interface residual > 3 mm vs
        # pygarment's own warning |program_mismatch_mm| > 3 mm) on re-instantiation-matched garments
        items = [self._item("a", True), self._item("b", False, "Shirt")]   # 'b' is not re-instantiation matched
        for it in items:
            for k, c in enumerate(it["graph"].constraints):
                c.meta["rule_seq"] = k                   # one stitching rule per seam relation
                c.meta["edge_drift_mm"] = 0.0
        self.assertGreater(relation_residual(items[0]["pattern"], items[0]["graph"].constraints[2]), 0.5)
        cs = P._constraint_stats(items, 0.5)
        fz = cs["freeze_criteria"]
        wc = fz["warning_coincidence"]
        self.assertEqual(wc["n_matched_garments"], 1)
        self.assertEqual(wc["n_rules_without_info"], 1)
        self.assertEqual(wc["n_rules"], 4)
        self.assertEqual((wc["tp"], wc["fp"], wc["fn"]), (2, 0, 0))   # the 6 mm and 5 mm seams, warned by the program
        self.assertEqual((wc["precision"], wc["recall"]), (1.0, 1.0))
        self.assertEqual(wc["status"], "met")
        self.assertEqual(fz["b2_share"]["n_b2"], 0)      # the large residuals are program-warned: not label errors
        self.assertEqual(fz["b2_share"]["share_residual_gt_mm"]["5"], 0.2)
        self.assertEqual(fz["uncertain_share"]["status"], "met")
        self.assertEqual(fz["coverage_harvested"]["status"], "met")
        self.assertEqual(fz["status"], "met")
        self.assertFalse(fz["gating"])
        self.assertAlmostEqual(fz["per_type_pass_rate"]["seam_equal"]["pass_0.5mm"], 0.6)
        fam = {(r["upper"], r["panel_family"]): r for r in cs["family_rows"]}
        self.assertEqual(fam[("FittedShirt", "back|front")]["n_residual_gt_0.5mm"], 1)
        self.assertEqual(fam[("FittedShirt", "back|front")]["n_relations"], 2)
        self.assertEqual(fam[("Shirt", "front|sleeve")]["median_residual_mm"] > 4.9, True)
        self.assertEqual(P._panel_family("right_sleeve_f2"), "sleeve_f")
        self.assertEqual(P._panel_family("sl_left_cuff_f"), "sl_cuff_f")

    def test_b2_needs_agreeing_program_and_stable_edges(self):
        it = self._item("a", True)
        for k, c in enumerate(it["graph"].constraints):
            c.meta["rule_seq"] = k
            c.meta["program_mismatch_mm"] = 0.0          # the program's interfaces agree ...
            c.meta["edge_drift_mm"] = 0.0                # ... and the edges did not drift: residuals are label errors
        fz = P._constraint_stats([it], 0.5)["freeze_criteria"]
        self.assertEqual(fz["b2_share"]["n_b2"], 2)
        self.assertEqual(fz["b2_share"]["status"], "not-met")
        for c in it["graph"].constraints:
            c.meta["edge_drift_mm"] = 10.0               # same residuals on drifted edges: stored-run drift (A_drift)
        fz = P._constraint_stats([it], 0.5)["freeze_criteria"]
        self.assertEqual(fz["b2_share"]["n_b2"], 0)
        self.assertEqual(fz["taxonomy"]["counts"]["A_drift"], 2)

    def test_freeze_unknown_without_program_info(self):
        it = self._item("a", True)
        for c in it["graph"].constraints:
            c.meta.pop("program_mismatch_mm", None)
        fz = P._constraint_stats([it], 0.5)["freeze_criteria"]
        self.assertEqual(fz["warning_coincidence"]["status"], "unknown")
        self.assertEqual(fz["status"], "unknown")


class CensusSampleIdTest(unittest.TestCase):
    def test_same_design_two_samples(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            h = d / "h"
            h.mkdir()
            p = clean_bodice()
            p.name = "design_x"                   # default-body and random-body garment of one design
            for sid in ("design_x", "design_x__rb1"):
                p.save(h / f"{sid}.pattern.json")
                seam_relations_from_stitches(p, provenance="harvested").save(h / f"{sid}.constraints.json")
            r = P.run_e0_spike({"out_dir": str(d / "e0"), "gt": {"dir": str(h), "loader": "ours"},
                                "gt_projected": {"enabled": False}})
            self.assertEqual(r["census"]["ground_truth"]["n_patterns"], 2)
            with (d / "e0" / "seam_census.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({x["pattern"] for x in rows}, {"design_x", "design_x__rb1"})
            self.assertEqual({x["design"] for x in rows}, {"design_x"})


class MirrorAsymmetryTest(unittest.TestCase):
    """D-011: the freeze taxonomy counts stored left/right asymmetry of harvested mirrors (it read 0 when mirror
    residuals went through `relation_residual`, which covers seam relations only)."""

    def _pattern(self, right_x):
        from sewable.core import Pattern
        sq = lambda xs: {"vertices": [[0, 0], [xs, 0], [xs, 300], [0, 300]],
                         "edges": [{"type": "line", "endpoints": [i, (i + 1) % 4], "role": "seam"} for i in range(4)]}
        return Pattern.from_json({"format": "gslm-lite", "version": 1, "units": "mm", "name": "m",
                                  "panels": {"left": sq(200.0), "right": sq(right_x)}, "stitches": []})

    def test_mirror_residual(self):
        from sewable.core import Constraint
        from sewable.eval.protocols import _mirror_residual
        c = Constraint("mirror", {"panel_a": "left", "panel_b": "right", "axis": {"point": [0, 0], "dir": [0, 1]}},
                       "harvested")
        self.assertLess(_mirror_residual(self._pattern(200.0), c), 0.5)
        self.assertGreater(_mirror_residual(self._pattern(230.0), c), 5.0)
        bad = Constraint("mirror", {"panel_a": "left", "panel_b": "nope", "axis": {"point": [0, 0], "dir": [0, 1]}},
                         "harvested")
        self.assertIsNone(_mirror_residual(self._pattern(200.0), bad))


if __name__ == "__main__":
    unittest.main()
