"""D-042: arc item v2, ["arc", s] with the signed sagitta at 0.1 mm."""
import math
import unittest

import numpy as np

from sewable.core.geometry import Arc, Line
from sewable.core.pattern import Panel
from sewable.gen.grammar_check import conforms
from sewable.gen.schema import (_decode_edge, _edge_tokens, _reflect_edge, arc_from_sagitta, arc_sagitta,
                                json_schema, mirror_panel, pattern_to_text)
from sewable.core.synth import gathered_skirt


def _arcs():
    rng = np.random.default_rng(0)
    out = []
    for ratio in (0.1, 0.5, 0.8, 0.95, 0.977, 0.99, 0.999, 1.0):
        for large in (False, True):
            for side in ("left", "right"):
                r = float(rng.uniform(50, 800))
                c = 2 * r * ratio
                ang = float(rng.uniform(0, 2 * math.pi))
                S = rng.uniform(-300, 300, 2)
                E = S + c * np.array([math.cos(ang), math.sin(ang)])
                out.append(Arc(S, E, r, large, side))
    return out


class SagittaTest(unittest.TestCase):
    def test_exact_inverse(self):
        for e in _arcs():
            d = arc_from_sagitta(e.pts[0], e.pts[1], arc_sagitta(e))
            self.assertAlmostEqual(d.length(), e.length(), places=5)
            np.testing.assert_allclose(d.point(0.5), e.point(0.5), atol=1e-5)

    def test_sign_and_size(self):
        S, E = np.array([0.0, 0.0]), np.array([100.0, 0.0])
        # travel +x: right of travel is -y
        minor_bulge_right = Arc(S, E, 80.0, False, "left")
        self.assertGreater(arc_sagitta(minor_bulge_right), 0)
        self.assertLess(minor_bulge_right.point(0.5)[1], 0)
        large = Arc(S, E, 80.0, True, "right")
        self.assertGreater(abs(arc_sagitta(large)), 50.0)
        self.assertLess(large.point(0.5)[1], 0)
        self.assertGreater(arc_sagitta(large), 0)
        self.assertIsInstance(arc_from_sagitta(S, E, 0.0), Line)

    def test_rounded_item_keeps_length_near_half_circle(self):
        """The v1 radius item lost up to 93 mm near c = 2r; the v2 item at 0.1 mm stays within 0.3 mm on exact ends."""
        for e in _arcs():
            tok = _edge_tokens(e, e.pts[0], e.pts[1])
            self.assertEqual(len(tok), 2)
            d = _decode_edge(tok, e.pts[0], e.pts[1])
            self.assertLessEqual(abs(d.length() - e.length()), 0.3, (e.radius, e.chord(), e.large_arc))

    def test_v1_item_still_decodes(self):
        S, E = np.array([0.0, 0.0]), np.array([100.0, 0.0])
        d = _decode_edge(["arc", 80, 1, "R"], S, E)
        self.assertEqual((d.radius, d.large_arc, d.center_side), (80.0, True, "right"))


class FlatArcTest(unittest.TestCase):
    def test_near_flat_arc_is_written_as_line_and_text_is_idempotent(self):
        from sewable.gen.schema import text_to_pattern
        S, E = np.array([0.0, 0.0]), np.array([100.0, 0.0])
        flat = Arc(S, E, 1.0e5, False, "left")            # sagitta 0.0125 mm
        self.assertLess(abs(arc_sagitta(flat)), 0.05)
        self.assertEqual(_edge_tokens(flat, S, E), ["line"])
        p = gathered_skirt()
        name = next(iter(p.panels))
        pan = p.panels[name]
        i, j = pan.endpoints[0]
        pan.edges[0] = Arc(pan.vertices[i], pan.vertices[j], 1.0e6, False, "left")
        text = pattern_to_text(p)
        q, h, _ = text_to_pattern(text)
        self.assertEqual(pattern_to_text(q, h), text)


class MirrorArcTest(unittest.TestCase):
    def test_reflection_flips_the_sign(self):
        for e in _arcs():
            m = _reflect_edge(e, [0.0, 0.0], [0.0, 1.0])
            self.assertAlmostEqual(arc_sagitta(m), -arc_sagitta(e), places=6)
            self.assertAlmostEqual(m.length(), e.length(), places=6)

    def test_reflected_panel_keeps_arcs(self):
        p = gathered_skirt()
        hits = 0
        for name, a in p.panels.items():
            if not any(isinstance(e, Arc) for e in a.edges) or not a.is_loop():
                continue
            b, emap, _ = mirror_panel(a, name + "_m", {"point": [0.0, 0.0], "dir": [0.0, 1.0]}, placement=False)
            for i, e in enumerate(a.edges):
                if not isinstance(e, Arc):
                    continue
                hits += 1
                f = b.edges[emap[i]]
                self.assertIsInstance(f, Arc)
                # reflection flips the side, the loop reversal flips the travel: the item is the same number
                self.assertAlmostEqual(arc_sagitta(f), arc_sagitta(e), places=6)
                self.assertAlmostEqual(f.length(), e.length(), places=6)
                tok = _edge_tokens(f, f.pts[0], f.pts[1])
                g = _decode_edge(tok, f.pts[0], f.pts[1])
                np.testing.assert_allclose(g.point(0.5), f.point(0.5), atol=0.1)
        self.assertGreater(hits, 0)


class ArcGrammarTest(unittest.TestCase):
    def test_text_with_arcs_conforms(self):
        p = gathered_skirt()
        text = pattern_to_text(p)
        self.assertIn('["arc",', text)
        self.assertTrue(conforms(text))
        edge = json_schema()["$defs"]["edge"]["oneOf"][3]
        self.assertEqual(len(edge["prefixItems"]), 2)


if __name__ == "__main__":
    unittest.main()
