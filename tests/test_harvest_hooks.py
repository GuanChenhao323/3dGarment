import unittest

from sewable.core import Pattern
from sewable.core.constraints import ConstraintGraph, GATHER_MIN
from sewable.harvest import HARVEST_VERSION
from sewable.harvest import hooks
from sewable.harvest.hooks import (TARGETS, HarvestRecorder, TrackedFloat, evaluate_expr, install_hooks, uninstall_hooks,
                                   walk_path, track_design, spec_to_final_edge_maps, final_edge_index)
from sewable.harvest.reinstantiate import harvest_design
from sewable.harvest.stub import FakePygarment, NEUTRAL_BODY, sample_design, Panel, StitchingRule, ops


def _harvest(kind, design=None):
    return harvest_design(design or sample_design(kind), dict(NEUTRAL_BODY), pygarment=FakePygarment(), name=kind)


class TargetsTest(unittest.TestCase):
    def test_every_target_resolves_on_the_stub(self):
        fake = FakePygarment()
        for key, spec in TARGETS.items():
            if key.startswith("_"):
                continue
            with self.subTest(key=key):
                walk_path(fake, spec["path"])

    def test_install_and_uninstall_restore_originals(self):
        fake = FakePygarment()
        before = (StitchingRule.__dict__["__init__"], Panel.__dict__["mirror"], ops.cut_corner,
                  fake.garmentcode.edge_factory.EdgeSeqFactory.__dict__["from_verts"])
        rec = HarvestRecorder()
        report = install_hooks(rec, fake)
        self.assertTrue(all(v == "ok" for v in report.values()), report)
        self.assertTrue(hooks.hooks_installed())
        self.assertIsNot(StitchingRule.__dict__["__init__"], before[0])
        self.assertIsInstance(fake.garmentcode.edge_factory.EdgeSeqFactory.__dict__["from_verts"], staticmethod)
        uninstall_hooks()
        after = (StitchingRule.__dict__["__init__"], Panel.__dict__["mirror"], ops.cut_corner,
                 fake.garmentcode.edge_factory.EdgeSeqFactory.__dict__["from_verts"])
        for a, b in zip(before, after):
            self.assertIs(a, b)
        self.assertFalse(hooks.hooks_installed())
        uninstall_hooks()   # idempotent

    def test_no_events_without_hooks(self):
        fake = FakePygarment()
        rec = HarvestRecorder()
        install_hooks(rec, fake)
        uninstall_hooks()
        fake.build_spec(sample_design("shirt"), NEUTRAL_BODY)
        self.assertEqual(rec.events, [])

    def test_hooks_uninstalled_after_program_error(self):
        design = sample_design("shirt")
        design["sleeve"]["cap_height"]["v"] = 0.5     # cap too short -> stub cut_corner raises
        with self.assertRaises(ValueError):
            _harvest("shirt", design)
        self.assertFalse(hooks.hooks_installed())


class HarvestTypesTest(unittest.TestCase):
    def test_shirt(self):
        p, g = _harvest("shirt")
        s = g.summary()
        self.assertEqual(s["mirror"], 3)
        self.assertEqual(s["dart"], 2)
        self.assertEqual(s["ease"], 4)
        self.assertGreater(s["seam_equal"], 0)
        self.assertGreater(s["dimension"], 0)
        self.assertNotIn("gather", s)
        for c in g.by_type("ease"):
            self.assertAlmostEqual(c.args["r_max"], 0.03)
            self.assertIn("sleeve", c.args["a"][0])            # cap (eased side) is the long side
            self.assertIn("sleeve.cap_ease", c.meta["lineage"]["design_params"])
            self.assertIn("projection", c.meta["sources"])
        for c in g.by_type("mirror"):
            self.assertTrue(c.args["panel_a"].startswith("right_"))
            self.assertTrue(c.args["panel_b"].startswith("left_"))
            self.assertEqual(c.args["axis"], {"point": [0.0, 0.0], "dir": [0.0, 1.0]})

    def test_gathered_skirt(self):
        p, g = _harvest("gathered_skirt")
        gathers = g.by_type("gather")
        self.assertEqual(len(gathers), 2)
        for c in gathers:
            self.assertAlmostEqual(c.args["r"], 1.5)
            self.assertGreaterEqual(c.args["r"], 1 + GATHER_MIN)
            self.assertTrue(c.args["a"][0].startswith("skirt_"))   # gathered side first
            self.assertEqual(c.meta["lineage"]["design_params"], ["skirt.ruffle"])
            self.assertEqual(c.meta["lineage"]["class"], "GatheredSkirt")
            st = p.stitches[c.meta["stitch"]]
            self.assertEqual((st.type, st.intent_source, st.meta["ratio"]), ("gather", "program", 1.5))

    def test_dart_skirt(self):
        p, g = _harvest("dart_skirt")
        s = g.summary()
        self.assertEqual(s["dart"], 4)
        self.assertEqual(s["mirror"], 2)
        for c in g.by_type("dart"):
            pn, v = c.args["apex"]
            panel = p.panels[pn]
            self.assertIn(v, panel.endpoints[c.args["leg1"][1]])
            self.assertIn(v, panel.endpoints[c.args["leg2"][1]])
        # waistband bottom split into 8 pieces by the stitching rule: all resolved
        self.assertEqual(sum(1 for c in g.by_type("seam_equal") if c.args["a"][0] == "waistband" or c.args["b"][0] == "waistband"), 9)

    def test_provenance_ids_and_meta(self):
        for kind in ("shirt", "gathered_skirt", "dart_skirt"):
            p, g = _harvest(kind)
            self.assertEqual(g.meta["harvest_version"], HARVEST_VERSION)
            self.assertEqual(g.meta["uncovered_stitches"], [])
            self.assertEqual(g.meta["hook_errors"], [])
            for c in g.constraints:
                self.assertEqual(c.provenance, "harvested")
                self.assertTrue(c.id.startswith("h:"))
                self.assertIn("lineage", c.meta)
            self.assertEqual(len({c.id for c in g.constraints}), len(g.constraints))
            # every unresolved event is a dimension on an edge that was later split/replaced
            self.assertTrue(all(u["kind"] == "dimension" for u in g.meta["unresolved"]))

    def test_every_stitch_has_exactly_one_seam_relation(self):
        for kind in ("shirt", "gathered_skirt", "dart_skirt"):
            with self.subTest(kind=kind):
                p, g = _harvest(kind)
                self.assertEqual(g.validate_against(p), [])
                for s in p.stitches:
                    rel = [c for c in g.by_type("seam_equal", "ease", "gather")
                           if {tuple(c.args["a"]), tuple(c.args["b"])} == {tuple(s.a), tuple(s.b)}]
                    self.assertEqual(len(rel), 1)

    def test_random_designs_and_bodies(self):
        import numpy as np
        from sewable.harvest.consistency import check_consistency
        from sewable.harvest.stub import sample_body
        rng = np.random.default_rng(11)
        fake = FakePygarment()
        for i in range(24):
            kind = ("shirt", "gathered_skirt", "dart_skirt")[i % 3]
            p, g = harvest_design(sample_design(kind, rng, default_prob=0.2), sample_body(rng), pygarment=fake, name=kind)
            self.assertEqual(g.validate_against(p), [])
            self.assertTrue(check_consistency(p, g)["all_pass"])

    def test_json_roundtrip(self):
        p, g = _harvest("shirt")
        g2 = ConstraintGraph.from_json(g.to_json())
        p2 = Pattern.from_json(p.to_json())
        self.assertEqual(g2.summary(), g.summary())
        self.assertEqual(g2.validate_against(p2), [])


class ResolutionTest(unittest.TestCase):
    def test_reversed_panels_are_remapped(self):
        p, g = _harvest("shirt")
        rev = [n for n, pan in p.panels.items() if pan.meta.get("reversed")]
        self.assertEqual(sorted(rev), ["left_back", "left_front", "left_sleeve"])
        maps = spec_to_final_edge_maps(p)
        n = p.panels["left_front"].n_edges()
        self.assertEqual(maps["left_front"][0], n - 1)
        self.assertEqual(final_edge_index(p, "right_front", 2), 2)
        # mirrored twins: each harvested seam relation on the left mirrors one on the right with equal lengths
        right = sorted(round(p.edge(c.args["a"]).length(), 6) for c in g.by_type("ease") if c.args["a"][0].startswith("right"))
        left = sorted(round(p.edge(c.args["a"]).length(), 6) for c in g.by_type("ease") if c.args["a"][0].startswith("left"))
        self.assertEqual(right, left)

    def test_dimension_expression_evaluates_to_value(self):
        design = sample_design("gathered_skirt")
        p, g = _harvest("gathered_skirt", design)
        dims = g.by_type("dimension")
        self.assertTrue(dims)
        for c in dims:
            self.assertAlmostEqual(evaluate_expr(c.args["expr"], NEUTRAL_BODY, design), c.args["value"], places=6)
            self.assertTrue(c.meta["lineage"]["body_measurements"])
            self.assertTrue(c.soft)
            self.assertIn(c.args["quantity"], g.quantities)
        band = [c for c in dims if c.args["quantity"] == "len:wb_front:0"][0]
        self.assertIn("body.waist", band.args["expr"])
        self.assertAlmostEqual(band.args["value"], 10 * (NEUTRAL_BODY["waist"] / 2 + 1.0))


class TrackedFloatTest(unittest.TestCase):
    def test_arithmetic_keeps_terms(self):
        w = TrackedFloat(76.0, "body.waist", {("body", "waist")})
        e = TrackedFloat(1.0, "design.wb.ease", {("design", "wb.ease")})
        x = w / 4 + e
        self.assertIsInstance(x, TrackedFloat)
        self.assertAlmostEqual(float(x), 20.0)
        self.assertEqual(x.terms, {("body", "waist"), ("design", "wb.ease")})
        self.assertEqual(evaluate_expr(x.expr, {"waist": 76.0}, {"wb": {"ease": {"v": 1.0}}}), 20.0)
        self.assertEqual((0 - w).expr, "(-body.waist)")
        self.assertEqual((-(0 - w)).expr, "body.waist")
        self.assertEqual((w + 0).expr, "body.waist")
        self.assertNotIsInstance(round(w), TrackedFloat)

    def test_track_design(self):
        d = track_design({"skirt": {"ruffle": {"v": 1.5, "range": [1, 2]}, "kind": {"v": "a"}}})
        self.assertIsInstance(d["skirt"]["ruffle"]["v"], TrackedFloat)
        self.assertEqual(d["skirt"]["ruffle"]["v"].expr, "design.skirt.ruffle")
        self.assertEqual(d["skirt"]["kind"]["v"], "a")


if __name__ == "__main__":
    unittest.main()
