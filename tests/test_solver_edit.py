import unittest

import numpy as np

from sewable.core import RESIDUAL_TOL_MM, Constraint, Quantity
from sewable.solver import residuals
from sewable.solver.edit import ExprError, apply_edit, safe_eval
from sewable.solver.fixtures import bodice_case, mirror_case, skirt_case


def _hard_ok(res):
    g = res.graph
    hard = {c.id for c in g.constraints if not (c.type == "dimension" and c.soft)}
    r = residuals(res.pattern, g)
    return max(abs(v) for k, v in r.items() if k in hard) < RESIDUAL_TOL_MM


class DimensionEditTest(unittest.TestCase):
    def test_dimension_edit_propagates_through_seam_equal(self):
        p, g = bodice_case()
        Lf, Lb = p.edge(("front", 1)).length(), p.edge(("back", 1)).length()
        r = apply_edit(p, g, {"kind": "dimension", "quantity": "front_side", "value": Lf + 20.0,
                              "define": {"kind": "edge_length", "refs": [["front", 1]]}})
        self.assertTrue(r.converged, r.summary())
        self.assertTrue(_hard_ok(r))
        self.assertAlmostEqual(r.pattern.edge(("front", 1)).length(), Lf + 20.0, delta=RESIDUAL_TOL_MM)
        # the stitched neighbour (back side seam, seam_equal h:0) followed
        self.assertAlmostEqual(r.pattern.edge(("back", 1)).length(), Lb + 20.0, delta=RESIDUAL_TOL_MM)
        self.assertIn("front_side", r.graph.quantities)
        self.assertNotIn("front_side", g.quantities)      # input graph untouched

    def test_existing_dimension_value_edit_overrides_expr(self):
        p, g = bodice_case()
        r = apply_edit(p, g, {"kind": "dimension", "quantity": "front_hem", "value": 262.0})
        self.assertTrue(r.converged, r.summary())
        self.assertAlmostEqual(r.pattern.edge(("front", 0)).length(), 262.0, delta=RESIDUAL_TOL_MM)
        c = [c for c in r.graph.constraints if c.args.get("quantity") == "front_hem"][0]
        self.assertNotIn("expr", c.args)
        self.assertEqual(c.meta["overridden_expr"], "0.25*waist + 25")

    def test_mirror_dimension_edit_moves_both_halves(self):
        p, g = mirror_case()
        r = apply_edit(p, g, {"kind": "dimension", "quantity": "front_r_hem", "value": 260.0})
        self.assertTrue(r.converged, r.summary())
        self.assertAlmostEqual(r.pattern.edge(("front", 0)).length(), 260.0, delta=RESIDUAL_TOL_MM)


class ConstraintEditTest(unittest.TestCase):
    def test_gather_ratio_edit(self):
        p, g = skirt_case()
        r = apply_edit(p, g, {"kind": "constraint", "id": "h:0", "args": {"r": 1.6}})
        self.assertTrue(r.converged, r.summary())
        La, Lb = r.pattern.edge(("skirt_f", 2)).length(), r.pattern.edge(("band_f", 0)).length()
        self.assertAlmostEqual(La / Lb, 1.6, places=4)
        self.assertAlmostEqual(Lb, 350.0, delta=RESIDUAL_TOL_MM)   # band dimension is hard
        self.assertEqual(g.constraints[0].args["r"], 1.5)

    def test_invalid_constraint_edit_rejected(self):
        p, g = skirt_case()
        with self.assertRaises(Exception):
            apply_edit(p, g, {"kind": "constraint", "id": "h:0", "args": {"r": 1.02}})


class VertexEditTest(unittest.TestCase):
    def test_vertex_is_pinned_and_rest_resolved(self):
        p, g = bodice_case()
        xy = p.panels["front"].vertices[3] + np.array([5.0, 8.0])
        r = apply_edit(p, g, {"kind": "vertex", "panel": "front", "index": 3, "xy": xy.tolist()})
        self.assertTrue(r.converged, r.summary())
        np.testing.assert_allclose(r.pattern.panels["front"].vertices[3], xy, atol=1e-12)
        self.assertTrue(_hard_ok(r))

    def test_vertex_edit_on_mirror_panel_goes_through_master(self):
        p, g = mirror_case()
        xy = p.panels["front_r"].vertices[2] + np.array([3.0, 3.0])
        r = apply_edit(p, g, {"kind": "vertex", "panel": "front_r", "index": 2, "xy": xy.tolist()})
        self.assertTrue(r.converged, r.summary())
        np.testing.assert_allclose(r.pattern.panels["front_r"].vertices[2], xy, atol=1e-9)
        self.assertLess(r.residuals["h:5"], 1e-9)


class BodyEditTest(unittest.TestCase):
    def test_body_measurements_reevaluate_expr(self):
        p, g = bodice_case()
        r = apply_edit(p, g, {"kind": "body", "measurements": {"waist": 960.0}})
        self.assertTrue(r.converged, r.summary())
        self.assertAlmostEqual(r.pattern.edge(("front", 0)).length(), 0.25 * 960 + 25, delta=RESIDUAL_TOL_MM)
        self.assertAlmostEqual(r.pattern.edge(("back", 0)).length(), 0.25 * 960 + 25, delta=RESIDUAL_TOL_MM)
        self.assertEqual(r.graph.meta["measurements"]["waist"], 960.0)
        self.assertEqual(r.graph.meta["measurements"]["wrist"], 180.0)

    def test_body_edit_through_gather(self):
        p, g = skirt_case()
        r = apply_edit(p, g, {"kind": "body", "measurements": {"waist": 940.0}})
        self.assertTrue(r.converged, r.summary())
        self.assertAlmostEqual(r.pattern.edge(("band_f", 0)).length(), 370.0, delta=RESIDUAL_TOL_MM)
        self.assertAlmostEqual(r.pattern.edge(("skirt_f", 2)).length(), 555.0, delta=RESIDUAL_TOL_MM)


class HarvestExprTest(unittest.TestCase):
    def test_dotted_harvest_expressions(self):
        names = {"body": {"waist": 80.0}, "design": {"waistband": {"ease": 1.0}}}
        self.assertAlmostEqual(safe_eval("10 * ((body.waist / 2) + design.waistband.ease)", names), 410.0)
        self.assertAlmostEqual(safe_eval("body.waist", {"body.waist": 7.0}), 7.0)
        for bad in ["body.__class__", "().__class__", "body", "design.waistband"]:
            with self.assertRaises(ExprError, msg=bad):
                safe_eval(bad, names)

    def test_body_edit_on_harvest_style_pattern(self):
        p, g = bodice_case(dims=False)
        p.meta["body"] = {"waist": 90.0}                       # cm, as harvest stores it
        p.meta["design"] = {"hem": {"ease": 2.5}}
        g.quantities["fh"] = Quantity("fh", "edge_length", [("front", 0)])
        c = Constraint("dimension", {"quantity": "fh", "value": 250.0,
                                     "expr": "10 * ((body.waist / 4) + design.hem.ease)"}, "harvested", soft=True)
        g.add(c)
        r = apply_edit(p, g, {"kind": "body", "measurements": {"waist": 96.0}})
        self.assertTrue(r.converged, r.summary())
        self.assertAlmostEqual(r.pattern.edge(("front", 0)).length(), 265.0, delta=RESIDUAL_TOL_MM)
        self.assertEqual(r.pattern.meta["body"]["waist"], 96.0)
        self.assertEqual(p.meta["body"]["waist"], 90.0)
        r = apply_edit(p, g, {"kind": "body", "measurements": {}, "design": {"hem": {"ease": 3.0}}})
        self.assertAlmostEqual(r.pattern.edge(("front", 0)).length(), 255.0, delta=RESIDUAL_TOL_MM)


class SafeEvalTest(unittest.TestCase):
    def test_arithmetic(self):
        self.assertAlmostEqual(safe_eval("0.5*bust + 20", {"bust": 900}), 470.0)
        self.assertAlmostEqual(safe_eval("max(waist, hip)/4 - (2**2)", {"waist": 800, "hip": 960}), 236.0)
        self.assertAlmostEqual(safe_eval("-sqrt(16) + abs(-3)", {}), -1.0)

    def test_rejects_unsafe_or_unknown(self):
        for bad in ["__import__('os').system('true')", "bust.real", "[1, 2]", "(lambda: 1)()", "9**99",
                    "open('x')", "bust if bust else 0", "neck", "1/0", "a = 1"]:
            with self.assertRaises(ExprError, msg=bad):
                safe_eval(bad, {"bust": 1.0})


if __name__ == "__main__":
    unittest.main()
