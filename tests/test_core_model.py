import unittest
import numpy as np
from sewable.core import ConstraintGraph, Constraint, ConstraintError, seam_relations_from_stitches, load_garmentcode
from sewable.core.synth import bodice_with_sleeves, gathered_skirt, inject_seam_error


class CoreModelTest(unittest.TestCase):
    def test_synth_patterns_are_ccw_loops(self):
        for p in (bodice_with_sleeves(), gathered_skirt()):
            for panel in p.panels.values():
                self.assertTrue(panel.is_loop())
                self.assertGreater(panel.area(), 0)

    def test_seam_relations_cover_every_stitch(self):
        p = bodice_with_sleeves()
        g = seam_relations_from_stitches(p)
        self.assertEqual(g.validate_against(p), [])
        self.assertEqual(len(g.by_type("seam_equal")), len(p.stitches))

    def test_gather_requires_ratio(self):
        q = gathered_skirt()
        g = seam_relations_from_stitches(q)
        self.assertEqual(g.by_type("gather")[0].args["r"], 1.5)
        for s in q.stitches:
            if s.type == "gather":
                s.meta.pop("ratio", None)
        with self.assertRaises(ConstraintError):
            seam_relations_from_stitches(q)

    def test_constraint_validation(self):
        with self.assertRaises(ConstraintError):
            Constraint("gather", {"a": ("x", 0), "b": ("y", 0), "r": 1.02}).validate()
        with self.assertRaises(ConstraintError):
            Constraint("mirror", {"panel_a": "a", "panel_b": "b", "axis": [0, 0]}).validate()
        c = Constraint("ease", {"a": ("x", 0), "b": ("y", 0), "r_max": 0.03}, "harvested")
        c.validate()

    def test_graph_json_roundtrip(self):
        p = bodice_with_sleeves()
        g = seam_relations_from_stitches(p)
        g.add(Constraint("mirror", {"panel_a": "front", "panel_b": "back", "axis": {"point": [0, 0], "dir": [0, 1]}}, "harvested"))
        g2 = ConstraintGraph.from_json(g.to_json())
        self.assertEqual(g2.summary(), g.summary())
        self.assertEqual(g2.validate_against(p), [])

    def test_pattern_json_roundtrip(self):
        p = bodice_with_sleeves()
        p2 = type(p).from_json(p.to_json())
        for name, panel in p.panels.items():
            np.testing.assert_allclose(panel.vertices, p2.panels[name].vertices, atol=1e-3)
        self.assertEqual(len(p2.stitches), len(p.stitches))

    def test_injected_seam_error_changes_length(self):
        p = bodice_with_sleeves()
        s = p.stitches[0]
        la = p.edge(s.a).length()
        q = inject_seam_error(p, 0, 4.0)
        self.assertGreater(abs(q.edge(s.a).length() - q.edge(s.b).length()), 1.0)
        self.assertAlmostEqual(p.edge(s.a).length(), la)  # original untouched


if __name__ == "__main__":
    unittest.main()
