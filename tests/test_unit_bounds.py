"""D-018: per-panel extent bound 20-5000 mm and garment-level median extent 100-1500 mm, in
`core.load_garmentcode` and in `pipeline.parse.normalise` (shared constants in `sewable.core.pattern`)."""
import copy
import unittest

import numpy as np

from sewable.core import UnitError, load_garmentcode
from sewable.core import pattern as core_pattern
from sewable.eval.fixtures import clean_bodice, to_gcd_spec
from sewable.pipeline.parse import load_any, pattern_to_patterngsl

WRONG_UNITS = {"x10": 10.0, "x25.4": 100.0 / 25.4}     # spec written in cm, read as dm / inch


def _wide_tier_spec():
    """Normal bodice spec plus a 320 cm x 40 cm gathered tier (cf. rand_BC8PYBM7KO skirt_front_4, 3,164 mm)."""
    spec = to_gcd_spec(clean_bodice())
    spec["pattern"]["panels"]["skirt_front_4"] = {
        "vertices": [[0.0, 0.0], [320.0, 0.0], [320.0, 40.0], [0.0, 40.0]],
        "edges": [{"endpoints": [0, 1]}, {"endpoints": [1, 2]}, {"endpoints": [2, 3]}, {"endpoints": [3, 0]}]}
    return spec


def _scaled_gslm(p, f):
    d = p.to_json()
    for pj in d["panels"].values():
        pj["vertices"] = (np.asarray(pj["vertices"]) * f).tolist()
        for ej in pj["edges"]:
            if "ctrl" in ej:
                ej["ctrl"] = (np.asarray(ej["ctrl"]) * f).tolist()
            if "radius" in ej:
                ej["radius"] = ej["radius"] * f
    return d


class UnitBoundsTest(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((core_pattern.MIN_EXTENT_MM, core_pattern.MAX_EXTENT_MM), (20.0, 5000.0))
        self.assertEqual((core_pattern.MIN_MEDIAN_EXTENT_MM, core_pattern.MAX_MEDIAN_EXTENT_MM), (100.0, 1500.0))

    def test_wide_tier_loads(self):
        p = load_garmentcode(_wide_tier_spec())
        self.assertAlmostEqual(max(p.panels["skirt_front_4"].bbox()), 3200.0, places=6)
        q = load_any(_wide_tier_spec())
        self.assertIn("skirt_front_4", q.panels)

    def test_clean_bodice_loads(self):
        p = load_garmentcode(to_gcd_spec(clean_bodice()))
        self.assertEqual(len(p.panels), 3)

    def test_wrong_units_in_meter_load_garmentcode(self):
        for tag, uim in WRONG_UNITS.items():
            spec = to_gcd_spec(clean_bodice())
            spec["properties"]["units_in_meter"] = uim
            with self.subTest(tag), self.assertRaises(UnitError):
                load_garmentcode(spec)
            with self.subTest(tag + " pipeline"), self.assertRaises(UnitError):
                load_any(copy.deepcopy(spec))

    def test_x10_caught_by_median_not_per_panel(self):
        # every bodice panel is ~400 mm -> ~4,000 mm at x10: inside the per-panel bound, outside the median bound
        spec = to_gcd_spec(clean_bodice())
        spec["properties"]["units_in_meter"] = 10.0
        with self.assertRaisesRegex(UnitError, "median panel extent"):
            load_garmentcode(spec)

    def test_scaled_vertices_pipeline_normalise(self):
        # gslm-lite path: Pattern.from_json does no unit check, so this exercises parse.normalise alone
        for tag, f in (("x10", 10.0), ("x25.4", 25.4)):
            with self.subTest(tag), self.assertRaises(UnitError):
                load_any(_scaled_gslm(clean_bodice(), f))
        with self.assertRaisesRegex(UnitError, "median panel extent"):
            load_any(_scaled_gslm(clean_bodice(), 10.0))
        self.assertEqual(len(load_any(_scaled_gslm(clean_bodice(), 1.0)).panels), 3)

    def test_patterngsl_mislabelled_units(self):
        p = clean_bodice()
        for tag, (written, label) in {"x10": ("mm", "cm"), "x25.4": ("mm", "in")}.items():
            d = pattern_to_patterngsl(p, scale=0.02, units=written)
            d["meta"]["units"] = label
            with self.subTest(tag), self.assertRaises(UnitError):
                load_any(d)

    def test_median_too_small(self):
        # x0.1 (mm data read as cm the other way round): ~42 mm panels pass per panel, fail the median
        with self.assertRaisesRegex(UnitError, "median panel extent"):
            load_any(_scaled_gslm(clean_bodice(), 0.1))


if __name__ == "__main__":
    unittest.main()
