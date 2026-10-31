"""D-014 / D-015 harvest rules: per-pair label-noise filter and removal of mirrors the program output breaks."""
import unittest

from sewable.core import Constraint, ConstraintGraph, seam_relations_from_stitches
from sewable.core.synth import bodice_with_sleeves, inject_seam_error
from sewable.harvest.reinstantiate import apply_label_noise_filter, declaration_credible, drop_inexact_mirrors


class LabelNoiseFilterTest(unittest.TestCase):
    """D-017: a declaration stays a training target while it is a credible reading of the stored geometry."""

    def setUp(self):
        self.p = bodice_with_sleeves()
        self.g = seam_relations_from_stitches(self.p, provenance="harvested")
        self.k = self.g.constraints[0].meta["stitch"]

    def test_outside_loose_band_becomes_uncertain_type_unchanged(self):
        la = self.p.edge(tuple(self.g.constraints[0].args["a"])).length()
        q = inject_seam_error(self.p, self.k, 0.2 * la)            # ~20 % > 8 % loose ease band
        n = apply_label_noise_filter(q, self.g)
        self.assertGreaterEqual(n, 1)
        self.assertTrue(self.g.constraints[0].meta.get("intent_uncertain"))
        for c in self.g.constraints:                               # the type is never changed by the filter
            self.assertEqual(c.type, "seam_equal")

    def test_inside_band_keeps_target_and_is_idempotent(self):
        q = inject_seam_error(self.p, self.k, 4.0)                 # a 4 mm plain fail is still a credible "plain"
        self.assertEqual(apply_label_noise_filter(q, self.g), 0)
        self.assertEqual(apply_label_noise_filter(q, self.g), 0)

    def test_d020_absolute_test_rescues_short_edges(self):
        # a 2 mm error is > 8 % of a 20 mm edge but within pygarment's 3 mm tolerance: credible (D-020)
        c = self.g.constraints[0]
        la = self.p.edge(tuple(c.args["a"])).length()
        q = inject_seam_error(self.p, self.k, 2.0)
        self.assertTrue(declaration_credible(q, c))
        self.assertTrue(declaration_credible(q, c, abs_mm=0.0) or 2.0 / la <= 0.08)

    def test_d020_band_is_around_declared_factor(self):
        # D-025: ease is an interval test, la/lb in [0.95, 1 + r_max + 0.05]; absolute test disabled so only the band
        # decides. Inside the interval or just above it fits; well above it, or a short side 'a', does not.
        c = self.g.constraints[0]
        a, b = c.args["a"], c.args["b"]
        p = inject_seam_error(self.p, self.k, 0.3 * self.p.edge(tuple(a)).length())   # ~30 % length difference
        la, lb = p.edge(tuple(a)).length(), p.edge(tuple(b)).length()
        if la < lb:
            a, b, la, lb = b, a, lb, la
        q = la / lb - 1.0
        self.assertGreater(q, 0.25)
        ease = lambda r_max, x=a, y=b: Constraint("ease", {"a": x, "b": y, "r_max": r_max}, "harvested")
        self.assertTrue(declaration_credible(p, ease(q + 0.2), abs_mm=0.0))          # inside the interval
        self.assertTrue(declaration_credible(p, ease(q - 0.03), abs_mm=0.0))         # 3 % above r_max
        self.assertFalse(declaration_credible(p, ease(q - 0.2), abs_mm=0.0))         # 20 % above r_max
        self.assertFalse(declaration_credible(p, ease(0.1, b, a), abs_mm=0.0))       # declared long side is short
        # gather keeps the point test around r
        self.assertTrue(declaration_credible(p, Constraint("gather", {"a": a, "b": b, "r": la / lb}, "harvested"),
                                             abs_mm=0.0))
        self.assertFalse(declaration_credible(p, Constraint("gather", {"a": a, "b": b, "r": la / lb + 0.3},
                                                            "harvested"), abs_mm=0.0))

    def test_d020_program_mismatch_category(self):
        la = self.p.edge(tuple(self.g.constraints[0].args["a"])).length()
        q = inject_seam_error(self.p, self.k, 0.2 * la)
        self.g.constraints[0].meta["program_factor_unexplained"] = True
        n = apply_label_noise_filter(q, self.g)
        m = self.g.constraints[0].meta
        self.assertTrue(m.get("program_mismatch_unexplained"))
        self.assertFalse(m.get("intent_uncertain"))
        self.assertEqual(self.g.meta["n_program_mismatch_unexplained"], 1)
        self.assertEqual(n, self.g.meta["n_intent_uncertain"])

    def test_d020_drift_cause(self):
        la = self.p.edge(tuple(self.g.constraints[0].args["a"])).length()
        q = inject_seam_error(self.p, self.k, 0.2 * la)
        self.g.constraints[0].meta["edge_drift_mm"] = 4.0
        apply_label_noise_filter(q, self.g)
        self.assertEqual(self.g.constraints[0].meta.get("uncertain_cause"), "stored_run_drift")

    def test_d020_dataset_switch(self):
        from sewable.gen.data import filter_graph
        self.g.constraints[0].meta["program_mismatch_unexplained"] = True
        types = {c.type for c in self.g.constraints}
        n = len(self.g.constraints)
        self.assertEqual(len(filter_graph(self.g, types).constraints), n - 1)          # default: not a target
        self.assertEqual(len(filter_graph(self.g, types, include_program_mismatch_unexplained=True).constraints), n)

    def test_lineage_explained_never_flagged(self):
        la = self.p.edge(tuple(self.g.constraints[0].args["a"])).length()
        self.g.constraints[0].meta["declared_via"] = "program_geometry"
        q = inject_seam_error(self.p, self.k, 0.2 * la)
        apply_label_noise_filter(q, self.g)
        self.assertFalse(self.g.constraints[0].meta.get("intent_uncertain"))


class MisalignmentDecisionTest(unittest.TestCase):
    """D-022: quarantine only for a systematic excess (ratio >= 2, Poisson p < 0.01, deviating rate >= 0.5 %)."""

    def test_synthetic_systematic_misalignment_triggers(self):
        from sewable.harvest.reinstantiate import misalignment_decision
        # 1 % residual rate in deviating garments at 3x the matched rate
        d = misalignment_decision(m_unc=33, m_all=10000, nd_unc=100, nd_all=10000)
        self.assertGreaterEqual(d["ratio"], 2.0)
        self.assertLess(d["poisson_p"], 0.01)
        self.assertTrue(d["misaligned"])

    def test_batch0_level_excess_does_not_trigger(self):
        from sewable.harvest.reinstantiate import misalignment_decision
        b0 = misalignment_decision(22, 125573, 20, 45190)            # batch 0 after D-020: 2.5x, p small, 0.044 %
        self.assertGreater(b0["ratio"], 2.0)
        self.assertLess(b0["poisson_p"], 0.01)
        self.assertFalse(b0["misaligned"])                           # rate far below 0.5 %
        pooled = misalignment_decision(123, 368760, 70, 134155)     # pooled b0-b2: 70 vs 44.7 expected
        self.assertAlmostEqual(pooled["expected_dev_nonincident"], 44.7, delta=0.1)
        self.assertLess(pooled["poisson_p"], 0.001)
        self.assertFalse(pooled["misaligned"])

    def test_poisson_sf(self):
        from sewable.harvest.reinstantiate import poisson_sf
        self.assertAlmostEqual(poisson_sf(0, 3.0), 1.0)
        self.assertAlmostEqual(poisson_sf(1, 3.0), 1.0 - 0.049787068, places=6)


class InexactMirrorTest(unittest.TestCase):
    def test_mirror_broken_in_program_output_is_dropped(self):
        p = bodice_with_sleeves()
        names = list(p.panels)
        g = ConstraintGraph()
        # two unrelated panels declared mirrors: the "program output" does not satisfy it
        g.add(Constraint("mirror", {"panel_a": names[0], "panel_b": names[1], "axis": {"point": [0, 0], "dir": [0, 1]}},
                         "harvested", id="h:0"))
        n = drop_inexact_mirrors(p, g)
        self.assertEqual(n, 1)
        self.assertEqual(g.by_type("mirror"), [])
        self.assertEqual(g.meta["dropped_mirror_inexact"][0]["panel_a"], names[0])


if __name__ == "__main__":
    unittest.main()


class BodyArchiveIdTest(unittest.TestCase):
    """D-016: random-body measurements map exactly onto the GCD body archive ids."""

    def test_exact_match_and_fallback(self):
        import os
        import tempfile
        from pathlib import Path
        import yaml
        from sewable.harvest import reinstantiate as R
        with tempfile.TemporaryDirectory() as d:
            arch = Path(d) / "measurements"
            arch.mkdir()
            for i, w in enumerate((70.12345, 80.5)):
                (arch / f"{i:05d}.yaml").write_text(yaml.safe_dump({"body": {"waist": w, "height": 170.0}}))
            old = os.environ.get(R.BODY_ARCHIVE_ENV)
            os.environ[R.BODY_ARCHIVE_ENV] = str(arch)
            try:
                gdir = Path(d) / "garments_5000_0" / "random_body" / "rand_X"
                body = {"waist": 80.5, "height": 170.0, "_derived": 3.0}
                self.assertEqual(R.body_id_for(gdir, body), "body_00001")
                self.assertTrue(R.body_id_for(gdir, {"waist": 99.0, "height": 170.0}).startswith("b"))   # hash fallback
                self.assertEqual(R.body_id_for(Path(d) / "default_body" / "rand_X", body), R.NEUTRAL_BODY_ID)
            finally:
                if old is None:
                    os.environ.pop(R.BODY_ARCHIVE_ENV)
                else:
                    os.environ[R.BODY_ARCHIVE_ENV] = old
