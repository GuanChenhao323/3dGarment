import unittest

import numpy as np

from sewable.core import ConstraintGraph, PROVENANCE
from sewable.compile import COMPILE_VERSION, CompileProfile, compile_pattern, geom

from tests.fixtures_check_compile import (add_grain, clean_bodice, clean_skirt, dart_panel, full_graph, mirrored_fronts,
                                          seam_graph, slot_panel)


def _on_or_inside(pts, poly, tol=0.05):
    inside = geom.point_in_polygon(pts, poly)
    near = geom.point_polyline_distance(pts, poly, True) <= tol
    return bool(np.all(inside | near))


class CutlineTest(unittest.TestCase):
    def test_cutline_outside_sewline_by_allowance(self):
        for p in (clean_bodice(), clean_bodice(0.02, "ease"), clean_skirt()):
            g = full_graph(p)
            cp = compile_pattern(p, g)
            for name, pc in cp.pieces.items():
                cut, sew = pc.cutline.value, pc.sewline.value
                self.assertGreater(geom.signed_area(cut), 0)
                self.assertEqual(geom.self_intersections(cut), [])
                self.assertTrue(_on_or_inside(sew, cut), name)
                for i, e in enumerate(p.panels[name].edges):
                    w = pc.allowance[i].value
                    for f in (0.3, 0.5, 0.7):
                        P = geom.edge_point_at_fraction(e, f)[0]
                        d = geom.point_polyline_distance(P[None], cut)[0]
                        self.assertAlmostEqual(d, w, delta=0.15 + 0.01 * w, msg=f"{p.name}/{name} edge {i} f={f}")

    def test_fine_roles_and_overrides(self):
        p = clean_bodice()
        p.panels["front"].meta["edge_roles"] = ["hem", "side", "armhole", "shoulder", "neckline", "fold"]
        p.panels["front"].meta["edge_roles_provenance"] = "harvested"
        prof = CompileProfile(role_overrides={"back:1": "side"})
        cp = compile_pattern(p, full_graph(p), prof)
        f = cp.pieces["front"]
        self.assertEqual([a.value for a in f.allowance], [30.0, 13.0, 10.0, 13.0, 6.0, 0.0])
        self.assertEqual(f.roles[1].provenance, "harvested")
        self.assertEqual(cp.pieces["back"].allowance[1].value, 13.0)
        self.assertEqual(cp.pieces["back"].roles[1].provenance, "configured")
        self.assertEqual(f.allowance[1].provenance, "configured")
        self.assertEqual(f.allowance[5].provenance, "harvested")  # fold constraint, zero allowance

    def test_loops_removed(self):
        cp = compile_pattern(slot_panel(), ConstraintGraph())
        pc = cp.pieces["slot"]
        self.assertGreaterEqual(pc.meta["loops_removed"], 1)
        self.assertEqual(geom.self_intersections(pc.cutline.value), [])
        self.assertEqual(geom.vertex_touches(pc.cutline.value), [])
        self.assertAlmostEqual(geom.signed_area(pc.cutline.value), 120.0 * 120.0, delta=1.0)

    def test_mitre_limit_and_hem_mirror(self):
        s = clean_skirt()
        cp = compile_pattern(s, full_graph(s))
        pc = cp.pieces["skirt_f"]
        self.assertIn("mirror_fold", pc.meta["corner_rules"])
        # at the hem / side corner the cut passes through the point where the side allowance line meets the
        # hem fold line (the hem sew line extended): distance to the side seam line == side allowance
        pan = s.panels["skirt_f"]
        V = pan.vertices[1]
        sew, k = pc.sewline.value, pc.sew_edge_start[1]
        hem_dir = (sew[k] - sew[k - 1]) / np.linalg.norm(sew[k] - sew[k - 1])  # last hem chord = fold line
        side_dir = (pan.vertices[2] - V) / np.linalg.norm(pan.vertices[2] - V)
        cut = pc.cutline.value
        on_fold = np.abs((cut - V) @ np.array([-hem_dir[1], hem_dir[0]])) < 0.05
        dist_side = np.abs((cut - V) @ np.array([-side_dir[1], side_dir[0]]))
        self.assertTrue(np.any(on_fold & (np.abs(dist_side - 10.0) < 0.1)))
        # square-ish corners never exceed the mitre limit
        p = clean_bodice()
        cpb = compile_pattern(p, full_graph(p), CompileProfile(miter_limit=1.0))
        for name, pcb in cpb.pieces.items():
            sew = pcb.sewline.value
            d = geom.point_polyline_distance(pcb.cutline.value, sew, True)
            self.assertLessEqual(d.max(), 1.0 * 30.0 * 10.0)  # bounded (intersect cap)


class NotchTest(unittest.TestCase):
    def test_supplied_mark_survives_compilation_and_dxf_readback(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from sewable.compile import read_dxf, write_dxf
        from sewable.core.constraints import Constraint

        p = clean_bodice()
        g = full_graph(p)
        relation = g.by_type("seam_equal")[0]
        a, b = relation.edge_refs()
        mark = g.add(Constraint("notch_pair", {"a": b, "s": 0.23, "b": a, "t": 0.62}, "harvested"))
        cp = compile_pattern(p, g)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "marked.dxf"
            write_dxf(cp, path)
            drawing = read_dxf(path)
        for edge, fraction in ((b, 0.23), (a, 0.62)):
            piece = cp.pieces[edge[0]]
            marks = [n for n in piece.notches if n.edge == edge[1]]
            self.assertEqual(len(marks), 1)
            n = marks[0]
            self.assertEqual((n.pair_id, n.relation, n.provenance, n.frac),
                             (mark.id, relation.id, "harvested", fraction))
            np.testing.assert_allclose(n.sew_xy, geom.edge_point_at_fraction(p.edge(edge), fraction)[0])
            points = [q["xy"] for q in drawing["blocks"][piece.name]["points"] if q["layer"] == "4"]
            self.assertLess(np.linalg.norm(np.asarray(points)-n.xy, axis=1).min(), 0.01)

    def test_notch_pairs_at_matching_fractions(self):
        for p in (clean_bodice(), clean_bodice(0.02, "ease"), clean_skirt()):
            g = full_graph(p)
            n_before = len(g.constraints)
            cp = compile_pattern(p, g)
            self.assertEqual(len(g.constraints), n_before)  # input graph untouched
            pairs = cp.graph.by_type("notch_pair")
            self.assertTrue(pairs)
            for c in pairs:
                self.assertEqual(c.provenance, "derived")
                self.assertTrue(c.id.startswith("d:"))
                A, B = c.args["a"], c.args["b"]
                rel = next(r for r in cp.graph.constraints if r.id == c.meta["relation"])
                st = p.stitches[c.meta["stitch"]]
                LA, LB = p.edge(A).length(), p.edge(B).length()
                sA = c.args["s"] * LA
                tB = (1.0 - c.args["t"]) if st.flip else c.args["t"]   # fraction from the matched start
                if rel.type == "seam_equal":
                    self.assertAlmostEqual(sA, tB * LB, delta=0.5)
                else:
                    self.assertAlmostEqual(c.args["s"], tB, delta=1e-4)
                for pn, ei, f in ((A[0], A[1], c.args["s"]), (B[0], B[1], c.args["t"])):
                    ns = [n for n in cp.pieces[pn].notches if n.pair_id == c.id and n.edge == ei]
                    self.assertEqual(len(ns), 1)
                    n = ns[0]
                    self.assertAlmostEqual(n.frac, f, places=5)
                    self.assertEqual(n.provenance, "derived")
                    self.assertEqual(n.depth, 4.0)
                    cut = cp.pieces[pn].cutline.value
                    self.assertLess(geom.point_polyline_distance(n.xy[None], cut)[0], 0.01)
                    # notch sits on the sew line point pushed out by the edge allowance
                    w = cp.pieces[pn].allowance[ei].value
                    self.assertAlmostEqual(np.linalg.norm(n.xy - n.sew_xy), w, delta=0.2)
                    self.assertEqual(len(n.as_tuple()), 5)

    def test_gather_notches_are_proportional(self):
        s = clean_skirt()
        cp = compile_pattern(s, full_graph(s))
        c = cp.graph.by_type("notch_pair")[0]
        self.assertAlmostEqual(c.args["s"], 1.0 - c.args["t"], places=5)  # flip=True, proportional

    def test_no_notches_without_stitch(self):
        p = clean_bodice()
        cp = compile_pattern(p, full_graph(p))
        n_seams = len(p.stitches)
        rel_ids = {c.meta["relation"] for c in cp.graph.by_type("notch_pair")}
        self.assertEqual(len(rel_ids), n_seams)


class AnnotationTest(unittest.TestCase):
    def test_grain_from_constraint_or_configured(self):
        p = clean_bodice()
        g = seam_graph(p)
        cp = compile_pattern(p, g)
        for pc in cp.pieces.values():
            self.assertEqual(pc.grain.provenance, "configured")
            d = pc.grain.value[1] - pc.grain.value[0]
            self.assertAlmostEqual(abs(d[1]) / np.linalg.norm(d), 1.0, places=6)
        add_grain(g, p, direction=(1.0, 1.0))
        cp2 = compile_pattern(p, g)
        for pc in cp2.pieces.values():
            self.assertEqual(pc.grain.provenance, "harvested")
            d = pc.grain.value[1] - pc.grain.value[0]
            self.assertAlmostEqual(d[0], d[1], places=6)
            self.assertTrue(geom.point_in_polygon(pc.grain.value.mean(axis=0)[None], pc.sewline.value)[0])

    def test_fold_line_and_piece_text(self):
        p = clean_bodice()
        cp = compile_pattern(p, full_graph(p))
        f = cp.pieces["front"]
        self.assertIsNotNone(f.fold)
        self.assertEqual(f.text["Fold"].value, "Y")
        self.assertEqual(f.allowance[5].value, 0.0)
        self.assertIsNone(cp.pieces["sleeve"].fold)
        self.assertEqual(cp.pieces["sleeve"].text["Fold"].value, "N")
        for pc in cp.pieces.values():
            self.assertEqual(set(pc.text), {"Piece Name", "Quantity", "Rotation", "Flip", "Tilt", "Fold", "Material"})
            self.assertLessEqual(len(pc.name), 20)
        self.assertEqual(cp.version, COMPILE_VERSION)

    def test_provenance_on_every_field(self):
        p, g, _ = mirrored_fronts()
        dp, dg = dart_panel()
        for pat, gr in ((p, g), (dp, dg), (clean_skirt(), None)):
            cp = compile_pattern(pat, gr)
            for k, v in cp.style.items():
                self.assertIn(v.provenance, PROVENANCE, k)
            for pc in cp.pieces.values():
                fields = [pc.sewline, pc.cutline, pc.grain] + pc.allowance + pc.roles + pc.drills + pc.annotations
                fields += list(pc.text.values()) + ([pc.fold] if pc.fold else [])
                for fld in fields:
                    self.assertIn(fld.provenance, PROVENANCE, fld)
                for n in pc.notches:
                    self.assertIn(n.provenance, PROVENANCE)
            self.assertIsInstance(cp.to_json(), dict)
        cd = compile_pattern(dp, dg)
        self.assertEqual(len(cd.pieces["dart_panel"].drills), 1)
        self.assertTrue(geom.point_in_polygon(cd.pieces["dart_panel"].drills[0].value[None],
                                              cd.pieces["dart_panel"].sewline.value)[0])

    def test_missing_gather_ratio_is_rejected(self):
        s = clean_skirt()
        s.stitches[0].meta.pop("ratio")
        with self.assertRaises(ValueError):
            compile_pattern(s, None)


class MirrorTest(unittest.TestCase):
    def test_explicit_by_default(self):
        p, g, _ = mirrored_fronts()
        cp = compile_pattern(p, g)
        self.assertEqual(set(cp.pieces), {"front_l", "front_r", "back"})
        self.assertEqual(cp.pieces["front_r"].text["Flip"].value, "N")
        self.assertLess(cp.meta["mirrors"][0]["residual_mm"], 1.0)

    def test_merge_on_fold_only_below_residual(self):
        p, g, _ = mirrored_fronts()
        cp = compile_pattern(p, g, CompileProfile(merge_mirrored=True))
        self.assertEqual(set(cp.pieces), {"front_l", "back"})
        self.assertEqual(cp.merged, {"front_r": "front_l"})
        fl = cp.pieces["front_l"]
        self.assertIsNotNone(fl.fold)
        self.assertEqual(fl.text["Fold"].value, "Y")
        self.assertEqual(fl.allowance[5].value, 0.0)
        self.assertFalse(any(n.edge == 5 for n in fl.notches))  # CF seam disappears with the merge
        p2, g2, _ = mirrored_fronts(perturb_mm=3.0)
        cp2 = compile_pattern(p2, g2, CompileProfile(merge_mirrored=True))
        self.assertIn("front_r", cp2.pieces)
        self.assertGreater(cp2.meta["mirrors"][0]["residual_mm"], 1.0)


if __name__ == "__main__":
    unittest.main()
