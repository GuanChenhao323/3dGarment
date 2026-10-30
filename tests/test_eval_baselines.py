import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sewable.core import FormatError, UnitError
from sewable.core.synth import gathered_skirt
from sewable.eval import baselines as B
from sewable.eval.fixtures import clean_bodice, write_fixture
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import seam_rows

FIX = Path(__file__).parent / "fixtures" / "eval"
TINY = {
    "chatgarment": FIX / "chatgarment_tiny",
    "garmentx": FIX / "garmentx_tiny_specification.json",
    "garmentgpt": FIX / "garmentx_tiny_specification.json",
    "aipparel": FIX / "aipparel_tiny.json",
    "sewformer": FIX / "sewformer_tiny.json",
    "sewingldm": FIX / "sewingldm_tiny.json",
    "patterngsl": FIX / "patterngsl_tiny.json",
}
ROUNDTRIP = [("aipparel", "aipparel"), ("aipparel_spec", "aipparel"), ("sewformer", "sewformer"),
             ("sewformer_spec", "sewformer"), ("sewingldm", "sewingldm"), ("chatgarment", "chatgarment"),
             ("garmentx", "garmentx"), ("garmentgpt", "garmentgpt"), ("patterngsl", "patterngsl")]


class _ValidPattern:
    def assertValidBaseline(self, p):
        self.assertTrue(p.panels)
        for pan in p.panels.values():
            self.assertTrue(pan.is_loop(), pan.name)
            self.assertGreater(pan.area(), 0, f"{pan.name} not CCW")
            self.assertTrue(20.0 <= max(pan.bbox()) <= 3000.0)
        g = B.baseline_graph(p)
        self.assertEqual(g.validate_against(p), [])
        self.assertEqual(len(g.by_type("seam_equal")), len(p.stitches))
        self.assertTrue(all(c.provenance == "derived" for c in g.constraints))
        for s in p.stitches:
            self.assertEqual(s.type, "unknown")          # intent not declared by the method
            self.assertEqual(s.meta.get("label"), "plain")
        self.assertIn("loader_report", p.meta)


class TinyFixtureTest(unittest.TestCase, _ValidPattern):
    """Hand-written fixtures: front CCW, back drawn CW; side seams (600 mm) stitched."""

    def test_each_loader_on_its_fixture(self):
        for name, path in TINY.items():
            with self.subTest(loader=name):
                p = B.load_baseline(name, path)
                self.assertValidBaseline(p)
                self.assertEqual(set(p.panels), {"front", "back"})
                self.assertTrue(p.panels["back"].meta.get("reversed"))
                self.assertEqual(len(p.stitches), 2)
                for s in p.stitches:  # remapped references still point at the two vertical 600 mm sides
                    for ref in (s.a, s.b):
                        e = p.edge(ref)
                        self.assertAlmostEqual(e.length(), 600.0, places=3)
                        self.assertAlmostEqual(abs(e.end[0] - e.start[0]), 0.0, places=6)
                    self.assertTrue(s.flip)
                    self.assertEqual(s.flip_source, "placement")
                self.assertTrue(all(r["status"] == "pass" for r in seam_rows(p, B.baseline_graph(p))))
                self.assertEqual(p.meta["source"], name if name != "garmentgpt" else "garmentgpt")

    def test_loaders_agree(self):
        ref = B.load_baseline("chatgarment", TINY["chatgarment"])
        for name, path in TINY.items():
            with self.subTest(loader=name):
                p = B.load_baseline(name, path)
                m = panel_iou_cd(p, ref)
                self.assertGreater(m["iou_mean"], 0.999)
                self.assertEqual(stitch_f1(p, ref, matching=m)["f1"], 1.0)

    def test_config_only_rejected(self):
        with self.assertRaises(FormatError) as cm:
            B.load_chatgarment(FIX / "chatgarment_config_only.json")
        self.assertIn("GarmentCode", str(cm.exception))


class RoundTripTest(unittest.TestCase, _ValidPattern):
    def test_synthetic_roundtrip_every_format(self):
        pats = [clean_bodice(), gathered_skirt()]
        for p in pats:
            for s in p.stitches:
                if s.type == "gather":
                    s.meta.setdefault("ratio", 1.5)
        with tempfile.TemporaryDirectory() as d:
            for fmt, loader in ROUNDTRIP:
                for p in pats:
                    with self.subTest(fmt=fmt, pattern=p.name):
                        q = B.load_baseline(loader, write_fixture(fmt, p, Path(d) / fmt))
                        self.assertValidBaseline(q)
                        m = panel_iou_cd(q, p)
                        self.assertGreater(m["iou_mean"], 0.99)
                        self.assertEqual(m["edge_count_acc"], 1.0)
                        self.assertEqual(stitch_f1(q, p, matching=m)["f1"], 1.0)


class ToleranceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _spec(self):
        return json.loads(TINY["garmentx"].read_text())

    def test_missing_stitches_reject_policy(self):
        s = self._spec()
        del s["pattern"]["stitches"]
        f = self.d / "x_specification.json"
        f.write_text(json.dumps(s))
        p = B.load_garmentx(f)
        rep = p.meta["loader_report"]
        self.assertEqual(rep["policy"], "reject")
        self.assertIn("stitches", rep["unknown"])
        with self.assertRaises(FormatError):
            B.load_garmentx(f, strict=True)

    def test_missing_placement_reported(self):
        s = self._spec()
        for pj in s["pattern"]["panels"].values():
            pj.pop("translation"), pj.pop("rotation")
        f = self.d / "y_specification.json"
        f.write_text(json.dumps(s))
        p = B.load_garmentx(f)
        self.assertIn("placement", p.meta["loader_report"]["unknown"])
        self.assertTrue(all(st.flip_source == "default" for st in p.stitches))

    def test_invalid_reference_dropped(self):
        s = self._spec()
        s["pattern"]["stitches"].append([{"panel": "front", "edge": 9}, {"panel": "ghost", "edge": 0}])
        f = self.d / "z_specification.json"
        f.write_text(json.dumps(s))
        p = B.load_garmentx(f)
        self.assertEqual(len(p.stitches), 2)
        self.assertTrue(p.meta["loader_report"]["dropped"])

    def test_unit_error(self):
        g = json.loads(TINY["patterngsl"].read_text())
        g["meta"]["units_in_meter"] = 1  # metres declared, cm given -> panels of 300 m
        f = self.d / "bad.gsl.json"
        f.write_text(json.dumps(g))
        with self.assertRaises(UnitError):
            B.load_patterngsl(f)

    def test_unpaired_tag_reported(self):
        a = json.loads(TINY["aipparel"].read_text())
        a["panels"][1]["edges"][2]["tag"] = None  # <t2> now on a single edge
        f = self.d / "a.json"
        f.write_text(json.dumps(a))
        p = B.load_aipparel(f)
        self.assertEqual(len(p.stitches), 1)
        self.assertTrue(any(x.get("tag") == "<t2>" for x in p.meta["loader_report"]["dropped"]))

    def test_registry(self):
        B.register_baseline("unit_test_method", lambda path, **kw: B.load_garmentx(path))
        p = B.load_baseline("UNIT_TEST_METHOD", TINY["garmentx"])
        self.assertEqual(len(p.stitches), 2)
        with self.assertRaises(KeyError):
            B.register_baseline("unit_test_method", B.load_garmentx)
        with self.assertRaises(KeyError):
            B.get_loader("no_such_method")
        B.BASELINES.pop("unit_test_method")

    def test_assumptions_isolated(self):
        for name in ("aipparel", "sewformer", "sewingldm", "patterngsl", "garmentcode_spec"):
            self.assertIn(name, B.ALL_ASSUMPTIONS)
        L = B.SEWINGLDM_ASSUMPTIONS["layout"]
        self.assertEqual(sum(b - a for a, b in L.values()), B.SEWINGLDM_ASSUMPTIONS["dim"])

    def test_fit_cubic_recovers_cubic(self):
        from sewable.core import CubicBezier
        S, C1, C2, E = np.array([0., 0.]), np.array([30., 40.]), np.array([70., 40.]), np.array([100., 0.])
        c = CubicBezier(S, C1, C2, E)
        pts = np.vstack([c.point(t) for t in np.linspace(0, 1, 30)[1:-1]])
        a, b = B.fit_cubic(S, E, pts)
        q = CubicBezier(S, a, b, E)
        dense_c, dense_q = c.point(np.linspace(0, 1, 400)), q.point(np.linspace(0, 1, 400))
        hausdorff = max(np.min(np.linalg.norm(dense_c - x, axis=1)) for x in dense_q)
        self.assertLess(hausdorff, 0.3)                        # mm on a 100 mm curve
        self.assertAlmostEqual(q.length(), c.length(), delta=0.5)


if __name__ == "__main__":
    unittest.main()
