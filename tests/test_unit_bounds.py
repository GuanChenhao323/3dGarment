"""D-018 / D-019: per-panel extent bound 20-5000 mm and garment-level median sanity bound 40-3000 mm, in
`core.load_garmentcode` and in `pipeline.parse.normalise` (shared constants in `sewable.core.pattern`); batch-level
unit check (median of garment medians 200-1000 mm per input directory) in the harvest and E0; `extent_tail` flag."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sewable.core import Pattern, UnitError, load_garmentcode
from sewable.core import pattern as core_pattern
from sewable.eval.protocols import batch_unit_check as e0_batch_unit_check
from sewable.harvest.reinstantiate import harvest_directory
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
        self.assertEqual((core_pattern.MIN_MEDIAN_EXTENT_MM, core_pattern.MAX_MEDIAN_EXTENT_MM), (40.0, 3000.0))
        self.assertEqual((core_pattern.BATCH_MEDIAN_MIN_MM, core_pattern.BATCH_MEDIAN_MAX_MM), (200.0, 1000.0))
        self.assertEqual((core_pattern.EXTENT_TAIL_MIN_MM, core_pattern.EXTENT_TAIL_MAX_MM), (100.0, 1500.0))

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
        # every bodice panel is >= 400 mm -> >= 4,000 mm at x10: inside the per-panel bound, outside the median bound
        self.assertGreaterEqual(core_pattern.median_extent(load_garmentcode(to_gcd_spec(clean_bodice())).panels), 400.0)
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
        # x0.07: ~30 mm panels pass per panel (>= 20 mm), fail the 40 mm garment sanity bound
        with self.assertRaisesRegex(UnitError, "median panel extent"):
            load_any(_scaled_gslm(clean_bodice(), 0.07))

    def test_small_and_long_garments_load_and_are_tail(self):
        # D-019: real medians reach 74 mm (rand_YD8ZS3W513) and 1,716 mm (rand_SUL9CEVVJM); both load, both tail
        for f in (0.18, 4.0):
            p = load_any(_scaled_gslm(clean_bodice(), f))
            med = core_pattern.median_extent(p.panels)
            self.assertTrue(core_pattern.is_extent_tail(med), med)
        self.assertFalse(core_pattern.is_extent_tail(core_pattern.median_extent(load_garmentcode(
            to_gcd_spec(clean_bodice())).panels)))


def _write_batch(root, scales, units_in_meter=100.0, batch="garments_5000_7"):
    """A GCD-layout input directory of bodices scaled by `scales`, written with `units_in_meter`."""
    for k, f in enumerate(scales):
        name = f"rand_T{k:04d}"
        spec = to_gcd_spec(Pattern.from_json(_scaled_gslm(clean_bodice(), f)))
        spec["properties"]["units_in_meter"] = units_in_meter
        d = Path(root) / batch / "default_body" / name
        d.mkdir(parents=True)
        (d / f"{name}_specification.json").write_text(json.dumps(spec))


class BatchUnitCheckTest(unittest.TestCase):
    """D-019 point 2: a whole directory with a wrong `units_in_meter` is rejected at batch level, even when every
    garment passes the per-panel and per-garment bounds."""
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sewable_units_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _harvest(self, scales, uim):
        _write_batch(self.tmp / "gcd", scales, uim)
        return harvest_directory(self.tmp / "gcd", self.tmp / "out", workers=1, pygarment="none")

    def test_correct_units_pass_and_report(self):
        s = self._harvest([0.6, 0.9, 1.2, 1.5, 0.2], 100.0)
        self.assertEqual(s["n_errors"], 0)
        r = s["batch_unit_check"]["garments_5000_7"]
        self.assertEqual(r["status"], "ok")
        self.assertTrue(200.0 <= r["median_of_medians_mm"] <= 1000.0)
        self.assertEqual(s["extent_tail"]["n"], 1)            # the 0.2 bodice (~85 mm) is kept and flagged
        self.assertEqual(s["extent_tail"]["n_low"], 1)

    def test_x10_directory_rejected(self):
        # small garments (~210-290 mm) read x10 land at 2,100-2,900 mm: pass per panel and per garment
        with self.assertRaisesRegex(UnitError, "batch unit check failed"):
            self._harvest([0.5, 0.6, 0.7, 0.55, 0.65], 10.0)
        s = json.loads((self.tmp / "out" / "harvest_summary.json").read_text())
        self.assertEqual(s["n_errors"], 0)
        self.assertGreater(s["batch_unit_check"]["garments_5000_7"]["median_of_medians_mm"], 2000.0)

    def test_selected_subset_records_skip(self):
        # D-019 review: a tail-selected re-harvest must say that it bypassed the batch check, not pass silently
        _write_batch(self.tmp / "gcd", [0.18, 0.19, 0.2], 100.0)
        s = harvest_directory(self.tmp / "gcd", self.tmp / "out", workers=1, pygarment="none", selected_subset=True)
        self.assertEqual(s["batch_unit_check"], "skipped (selected subset)")
        self.assertEqual(s["batch_unit_values"]["garments_5000_7"]["status"], "fail")
        self.assertEqual(s["extent_tail"]["n"], 3)

    def test_x25_4_directory_rejected(self):
        # ~60-85 mm garments read as inches (x25.4) land at 1,500-2,200 mm: pass per panel and per garment
        with self.assertRaisesRegex(UnitError, "batch unit check failed"):
            self._harvest([0.14, 0.16, 0.18, 0.2, 0.15], 100.0 / 25.4)

    def test_e0_batch_check(self):
        pats = [{"pattern": Pattern.from_json(_scaled_gslm(clean_bodice(), f))} for f in (5.0, 6.0, 7.0)]
        for it in pats:
            it["pattern"].meta["batch"] = "garments_5000_9"
        r = e0_batch_unit_check(pats)["garments_5000_9"]
        self.assertEqual(r["status"], "fail")
        self.assertEqual(r["n_extent_tail"], 3)
        ok = e0_batch_unit_check([{"pattern": load_garmentcode(to_gcd_spec(clean_bodice()))}])["-"]
        self.assertEqual(ok["status"], "ok")


if __name__ == "__main__":
    unittest.main()
