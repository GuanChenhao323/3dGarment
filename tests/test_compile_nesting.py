import itertools
import unittest

import numpy as np

from sewable.compile import CompileProfile, compile_pattern, geom
from sewable.compile.nesting import _grain_aligned, _rot, nest_strip

from tests.fixtures_check_compile import clean_bodice, clean_skirt, full_graph, mirrored_fronts


def placed_polys(cp, res):
    out = []
    for pl in res["placements"]:
        poly, _ = _grain_aligned(cp.pieces[pl["piece"]])
        out.append(poly @ _rot(pl["rotation_deg"]).T + np.asarray(pl["offset"]))
    return out


class NestingTest(unittest.TestCase):
    def test_utilisation_and_no_overlap(self):
        for p in (clean_bodice(), clean_skirt()):
            cp = compile_pattern(p, full_graph(p))
            res = nest_strip(cp, 1500.0, engine="raster")
            self.assertEqual(res["engine"], "raster-bl")
            self.assertGreater(res["utilisation"], 0.0)
            self.assertLessEqual(res["utilisation"], 1.0)
            self.assertEqual(res["unplaced"], [])
            self.assertEqual(len(res["placements"]), len(cp.pieces))
            polys = placed_polys(cp, res)
            for poly in polys:
                self.assertGreaterEqual(poly[:, 1].min(), -1e-6)
                self.assertLessEqual(poly[:, 1].max(), 1500.0 + 1e-6)
            for a, b in itertools.combinations(polys, 2):
                self.assertFalse(geom.point_in_polygon(a, b).any())
                self.assertFalse(geom.point_in_polygon(b, a).any())

    def test_rotations_respect_grain(self):
        p = clean_bodice()
        cp = compile_pattern(p, full_graph(p), CompileProfile(rotation_mode="one_way"))
        res = nest_strip(cp, 1500.0, allow_rotations=cp.profile.allowed_rotations(), engine="raster")
        self.assertEqual({pl["rotation_deg"] for pl in res["placements"]}, {0})
        res2 = nest_strip(cp, 1500.0, allow_rotations=(0, 90, 180), engine="raster")
        self.assertTrue({pl["rotation_deg"] for pl in res2["placements"]} <= {0, 180})
        # grain lies along the roll (+x) after placement
        for pl in res["placements"]:
            g = cp.pieces[pl["piece"]].grain.value
            d = (g[1] - g[0]) @ _rot(pl["base_rotation_deg"]).T
            self.assertAlmostEqual(abs(d[1]), 0.0, places=6)

    def test_mirrored_pieces_and_narrow_fabric(self):
        p, g, _ = mirrored_fronts()
        cp = compile_pattern(p, g)
        res = nest_strip(cp, 1500.0, engine="raster")
        self.assertEqual({pl["piece"] for pl in res["placements"]}, {"front_l", "front_r", "back"})
        narrow = nest_strip(cp, 150.0, engine="raster")
        self.assertTrue(narrow["unplaced"])


if __name__ == "__main__":
    unittest.main()
