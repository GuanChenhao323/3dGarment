import os
import tempfile
import unittest

import numpy as np

from sewable.core import Constraint, Stitch
from sewable.core.synth import inject_seam_error, inject_spike
from sewable.check import CheckConfig, check_pattern
from sewable.compile import compile_pattern, write_dxf

from tests.fixtures_check_compile import (add_folds, add_grain, clean_bodice, clean_skirt, dart_panel,
                                          drop_first_cut_polyline, full_graph, mirrored_fronts, seam_graph)


def fails(rep, level, check):
    return [i for i in rep.failures(level) if i.check == check]


class CleanGarmentsTest(unittest.TestCase):
    def test_clean_patterns_pass_t0_t2_and_spr(self):
        cases = [(clean_bodice(), None), (clean_bodice(0.02, "ease"), None), (clean_skirt(), None)]
        for p, _ in cases:
            for g in (full_graph(p), None):
                rep = check_pattern(p, g)
                for lv in ("T0", "T1", "T2"):
                    self.assertTrue(rep.passed(lv), f"{p.name} {lv} graph={g is not None}\n{rep}")
                self.assertTrue(rep.spr())
                self.assertTrue(rep.passed("T2g") or g is None)
                if g is None:
                    self.assertTrue(rep.by_check("intent_missing"))

    def test_unevaluated_layers_are_skipped(self):
        p = clean_bodice()
        rep = check_pattern(p, full_graph(p))
        for lv in ("T3", "T4", "T5"):
            self.assertEqual(rep.status(lv), "skip")


class SeamTest(unittest.TestCase):
    def test_injected_4mm_seam_error_fails_t2_with_ids(self):
        p = clean_bodice()
        g = full_graph(p)
        q = inject_seam_error(p, 0, 4.0)
        rep = check_pattern(q, g)
        self.assertFalse(rep.spr())
        f = [i for i in fails(rep, "T2", "seam_length") if i.ids["stitch"] == 0]
        self.assertEqual(len(f), 1)
        self.assertEqual(f[0].ids["panels"], ["front", "back"])
        self.assertEqual(f[0].ids["edges"], [1, 1])
        self.assertAlmostEqual(f[0].value, 4.0, places=3)
        self.assertEqual(f[0].threshold, 3.0)
        self.assertEqual(f[0].unit, "mm")

    def test_2mm_error_warns(self):
        p = clean_bodice()
        rep = check_pattern(inject_seam_error(p, 0, 2.0), full_graph(p))
        w = [i for i in rep.warnings("T2") if i.check == "seam_length" and i.ids["stitch"] == 0]
        self.assertEqual(len(w), 1)

    def test_gather_passes_only_when_declared(self):
        s = clean_skirt()
        ok = check_pattern(s, full_graph(s))
        self.assertTrue(ok.passed("T2"))
        self.assertEqual(ok.by_check("gather_ratio")[0].status, "pass")
        relabelled = check_pattern(s, full_graph(s, relabel_plain=True))
        self.assertFalse(relabelled.passed("T2"))
        self.assertTrue(fails(relabelled, "T2", "seam_length"))
        # unknown intent and no graph: scored as plain, never re-labelled as gather from the 1.5 ratio
        s2 = clean_skirt()
        s2.stitches[0].type = "unknown"
        rep = check_pattern(s2, None)
        self.assertFalse(rep.passed("T2"))
        self.assertTrue(rep.by_check("intent_missing"))

    def test_gather_ratio_mismatch(self):
        s = clean_skirt()
        g = full_graph(s)
        g.by_type("gather")[0].args["r"] = 1.8
        rep = check_pattern(s, g)
        self.assertTrue(fails(rep, "T2", "gather_ratio"))

    def test_ease_bounds(self):
        for ease, status in ((0.02, "pass"), (0.06, "warn"), (0.12, "fail")):
            p = clean_bodice(ease, "ease")
            rep = check_pattern(p, full_graph(p))
            st = {i.status for i in rep.by_check("ease_ratio")}
            self.assertEqual(st, {status}, f"ease {ease}")
        p = clean_bodice(0.02, "ease")
        self.assertFalse(check_pattern(p, full_graph(p, relabel_plain=True)).passed("T2"))

    def test_ease_orientation_warns(self):
        p = clean_bodice(0.02, "ease")
        g = full_graph(p)
        for c in g.by_type("ease"):
            c.args["a"], c.args["b"] = c.args["b"], c.args["a"]
        rep = check_pattern(p, g)
        self.assertTrue(rep.by_check("ease_orientation"))
        self.assertTrue(rep.passed("T2"))

    def test_missing_relation_flags_t0_and_intent(self):
        p = clean_bodice()
        g = full_graph(p)
        g.constraints = [c for c in g.constraints if c.meta.get("stitch") != 1]
        rep = check_pattern(p, g)
        self.assertTrue(fails(rep, "T0", "seam_relation_missing"))
        self.assertTrue(rep.by_check("intent_missing"))
        self.assertTrue(rep.spr())  # still evaluated as plain and equal

    def test_bad_stitch_ref_blocks_t1_t2(self):
        p = clean_bodice()
        p.stitches.append(Stitch(("front", 99), ("back", 0)))
        rep = check_pattern(p)
        self.assertTrue(fails(rep, "T0", "bad_stitch_ref"))
        self.assertEqual(rep.status("T1"), "skip")
        self.assertFalse(rep.spr())

    def test_darts(self):
        p, g = dart_panel()
        rep = check_pattern(p, g)
        self.assertEqual({i.status for i in rep.by_check("dart_leg_length")}, {"pass"})
        self.assertEqual({i.status for i in rep.by_check("dart_apex")}, {"pass"})
        p2, g2 = dart_panel(leg2_shift=30.0)
        rep2 = check_pattern(p2, g2)
        self.assertTrue(fails(rep2, "T2", "dart_leg_length"))
        g3 = dart_panel()[1]
        g3.by_type("dart")[0].args["apex"] = ("dart_panel", 2)
        self.assertTrue(fails(check_pattern(p, g3), "T2", "dart_apex"))

    def test_mirror_residual(self):
        p, g, _ = mirrored_fronts()
        self.assertEqual({i.status for i in check_pattern(p, g).by_check("mirror_residual")}, {"pass"})
        p2, g2, _ = mirrored_fronts(perturb_mm=5.0)
        self.assertTrue(fails(check_pattern(p2, g2), "T2", "mirror_residual"))

    def test_corner_discontinuity_from_wrong_flip(self):
        from sewable.core import Line, Panel, Pattern

        def square(name):
            V = np.array([(0, 0), (100, 0), (100, 100), (0, 100)], float)
            return Panel(name, V, [(i, (i + 1) % 4) for i in range(4)], [Line(V[i], V[(i + 1) % 4]) for i in range(4)],
                         roles=["hem", "seam", "seam", "seam"])

        def pattern(flip2):
            st = [Stitch(("A", 1), ("B", 3), flip=True, type="plain"), Stitch(("A", 2), ("B", 2), flip=flip2, type="plain")]
            return Pattern("L", {"A": square("A"), "B": square("B")}, st)

        good = check_pattern(pattern(True))
        self.assertTrue(good.by_check("corner_continuity"))
        self.assertFalse(good.by_check("corner_discontinuity"))
        bad = check_pattern(pattern(False))
        w = bad.by_check("corner_discontinuity")
        self.assertTrue(w)
        self.assertEqual(w[0].status, "warn")


class CutGeometryTest(unittest.TestCase):
    def test_spike_fails_t1(self):
        p = clean_bodice()
        q = inject_spike(p, "front", 3, push_mm=300.0)
        rep = check_pattern(q, full_graph(p))
        f = fails(rep, "T1", "spike")
        self.assertTrue(f)
        self.assertEqual(f[0].ids, {"panel": "front", "vertex": 3})
        self.assertLess(f[0].value, 20.0)
        self.assertFalse(rep.spr())

    def test_clockwise_panel_fails(self):
        p = clean_bodice()
        p.panels["sleeve"].reverse()
        rep = check_pattern(p)
        self.assertTrue(fails(rep, "T1", "orientation_cw"))

    def test_unit_error_fails(self):
        p = clean_bodice()
        pan = p.panels["sleeve"]
        pan.vertices = pan.vertices * 25.4
        for e in pan.edges:
            e.pts = [q * 25.4 for q in e.pts]
        rep = check_pattern(p)
        self.assertTrue(fails(rep, "T1", "unit_extent"))


class GrainTest(unittest.TestCase):
    def test_missing_grain_strict_fails_lenient_warns(self):
        p = clean_bodice()
        g = add_folds(seam_graph(p), p)
        strict = check_pattern(p, g, CheckConfig(grain_policy="strict"))
        self.assertEqual(len(fails(strict, "T2g", "grain_present")), 3)
        self.assertTrue(strict.spr())  # T2g is not part of SPR
        lenient = check_pattern(p, g, CheckConfig(grain_policy="lenient"))
        self.assertFalse(lenient.failures("T2g"))
        self.assertEqual(len([i for i in lenient.warnings("T2g") if i.check == "grain_present"]), 3)
        ok = check_pattern(p, full_graph(p), CheckConfig(grain_policy="strict"))
        self.assertTrue(ok.passed("T2g"))

    def test_grain_judged_against_declaration_under_mirror(self):
        p, g, _ = mirrored_fronts()
        self.assertEqual({i.status for i in check_pattern(p, g).by_check("grain_mirror")}, {"pass"})
        # a diagonal grain declared identically on both halves is NOT preserved by the mirror
        for c in g.by_type("grain"):
            if c.args["panel"] in ("front_l", "front_r"):
                c.args["dir"] = [1.0, 1.0]
        self.assertTrue(fails(check_pattern(p, g), "T2g", "grain_mirror"))

    def test_fold_checks(self):
        p = clean_bodice()
        g = seam_graph(p)
        add_grain(g, p)
        rep = check_pattern(p, g)
        self.assertTrue(rep.by_check("fold_undeclared"))
        g.add(Constraint("fold", {"panel": "front", "edge": 1}, "predicted"))  # stitched side seam
        self.assertTrue(fails(check_pattern(p, g), "T2g", "fold_edge"))

    def test_compiled_grain_matches_declaration(self):
        p = clean_bodice()
        g = seam_graph(p)
        add_grain(g, p, direction=(1.0, 0.2))
        cp = compile_pattern(p, g)
        rep = check_pattern(p, g, compiled=cp, cfg=CheckConfig(run_nesting=False))
        self.assertEqual({i.status for i in rep.by_check("grain_compiled")}, {"pass"})


class ExportLayersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_t3_t4_pass_on_clean_compile(self):
        p = clean_bodice()
        g = full_graph(p)
        cp = compile_pattern(p, g)
        rep = check_pattern(p, g, compiled=cp)
        self.assertTrue(rep.passed("T3"), str(rep))
        self.assertTrue(rep.by_check("audit_sewline"))
        u = rep.by_check("marker_utilisation")[0]
        self.assertGreater(u.value, 0.0)
        self.assertLessEqual(u.value, 1.0)
        self.assertEqual(rep.by_check("cad_import")[0].status, "skip")

    def test_broken_dxf_fails_t3(self):
        p = clean_bodice()
        g = full_graph(p)
        cp = compile_pattern(p, g)
        good = os.path.join(self.tmp.name, "good.dxf")
        bad = os.path.join(self.tmp.name, "bad.dxf")
        write_dxf(cp, good)
        drop_first_cut_polyline(good, bad)
        rep = check_pattern(p, g, compiled=cp, dxf_path=bad, cfg=CheckConfig(run_nesting=False))
        self.assertFalse(rep.passed("T3"))
        f = fails(rep, "T3", "cut_line")
        self.assertEqual(len(f), 1)
        self.assertEqual(f[0].ids["block"], cp.pieces["front"].name)
        self.assertTrue(rep.spr())  # export problems do not change sewability

    def test_structural_only_from_path(self):
        p = clean_bodice()
        g = full_graph(p)
        path = os.path.join(self.tmp.name, "x.dxf")
        write_dxf(compile_pattern(p, g), path)
        rep = check_pattern(p, g, dxf_path=path)
        self.assertTrue(rep.passed("T3"), str(rep))
        self.assertEqual(rep.by_check("roundtrip")[0].status, "skip")

    def test_cad_results_hook(self):
        p = clean_bodice()
        g = full_graph(p)
        cp = compile_pattern(p, g)
        cad = {"CLO3D": {"imported": True, "n_pieces": 3, "sewing_length_ok": True},
               "VStitcher": {"imported": True, "notches_ok": False}}
        rep = check_pattern(p, g, compiled=cp, cad_results=cad, cfg=CheckConfig(run_nesting=False))
        self.assertEqual(len(rep.by_check("cad_import")), 2)
        self.assertTrue(fails(rep, "T3", "cad_notches"))


class SimulationTest(unittest.TestCase):
    def test_sim_results(self):
        p = clean_bodice()
        g = full_graph(p)
        good = {"static_reached": True, "penetrations": 0, "n_vertices": 5000, "seam_alignment_mm": {0: 0.5, 1: 1.2}}
        self.assertTrue(check_pattern(p, g, sim_results=good).passed("T5"))
        bad = {"static_reached": False, "penetrations": 200, "n_vertices": 5000, "seam_alignment_mm": [0.5, 25.0]}
        rep = check_pattern(p, g, sim_results=bad)
        self.assertEqual({i.check for i in rep.failures("T5")}, {"static_reached", "penetrations", "seam_alignment"})
        self.assertEqual(check_pattern(p, g).status("T5"), "skip")


if __name__ == "__main__":
    unittest.main()
