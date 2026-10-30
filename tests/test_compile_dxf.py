import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sewable.compile import COMPILE_VERSION, CompileProfile, compile_pattern, read_dxf, roundtrip, write_dxf
from sewable.compile.dxf import PIECE_KEYS, STYLE_KEYS, ezdxf_crosscheck

from tests.fixtures_check_compile import clean_bodice, clean_skirt, full_graph, mirrored_fronts


class DxfTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = clean_bodice()
        self.g = full_graph(self.p)
        self.cp = compile_pattern(self.p, self.g, CompileProfile(creation_datetime="2026-10-30 12:00:00"))
        self.path = os.path.join(self.tmp.name, "b.dxf")
        self.meta = write_dxf(self.cp, self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_items_pass(self):
        items = roundtrip(self.p, self.g, os.path.join(self.tmp.name, "r.dxf"), tol_mm=0.5)
        self.assertTrue(items)
        for it in items:
            self.assertEqual(it.status, "pass", str(it))
            self.assertEqual(it.level, "T3")

    def test_structure(self):
        d = read_dxf(self.path)
        self.assertEqual(set(d["blocks"]), {pc.name for pc in self.cp.pieces.values()})
        self.assertEqual(sorted(i["name"] for i in d["inserts"]), sorted(d["blocks"]))
        for k in STYLE_KEYS:
            self.assertIn(k, d["style_text"])
        self.assertEqual(d["style_text"]["Units"], "METRIC")
        self.assertEqual(d["style_text"]["Creation Date"], "10/30/2026")
        self.assertEqual(d["style_text"]["Curve Tolerance"], "0.10")
        for name, blk in d["blocks"].items():
            self.assertEqual(set(d["piece_text"][name]), set(PIECE_KEYS))
            layers = {e["layer"] for key in ("polylines", "lines", "points", "texts") for e in blk[key]}
            self.assertTrue(all(l.isdigit() for l in layers), layers)
            self.assertEqual(len([q for q in blk["polylines"] if q["layer"] == "1"]), 1)
            self.assertEqual(len([q for q in blk["polylines"] if q["layer"] == "14"]), 1)
            self.assertEqual(len([q for q in blk["lines"] if q["layer"] == "7"]), 1)
            self.assertTrue([q for q in blk["points"] if q["layer"] == "2"])
            self.assertEqual(blk["inserts"], [])
        text = Path(self.path).read_text()
        self.assertIn(f"sewable compile_version {COMPILE_VERSION}", text)
        self.assertIn("AC1009", text)
        text.encode("ascii")

    def test_notch_encoding(self):
        d = read_dxf(self.path)
        for pc in self.cp.pieces.values():
            pts = [q for q in d["blocks"][pc.name]["points"] if q["layer"] == "4"]
            self.assertEqual(len(pts), len(pc.notches))
            for q in pts:
                self.assertAlmostEqual(q["depth"], 4.0)
                self.assertEqual(q["width"], 0.0)
        cpv = compile_pattern(self.p, self.g, CompileProfile(notch_shape="V", notch_layer=81))
        pv = os.path.join(self.tmp.name, "v.dxf")
        write_dxf(cpv, pv)
        dv = read_dxf(pv)
        q = [q for b in dv["blocks"].values() for q in b["points"] if q["layer"] == "81"]
        self.assertTrue(q)
        self.assertAlmostEqual(q[0]["width"], 8.0)

    def test_geometry_precision(self):
        d = read_dxf(self.path)
        for pc in self.cp.pieces.values():
            sew = [q["pts"] for q in d["blocks"][pc.name]["polylines"] if q["layer"] == "14"][0]
            np.testing.assert_allclose(sew, pc.sewline.value, atol=0.006)

    def test_fold_line_layer6_for_merged(self):
        p, g, _ = mirrored_fronts()
        cp = compile_pattern(p, g, CompileProfile(merge_mirrored=True))
        path = os.path.join(self.tmp.name, "m.dxf")
        write_dxf(cp, path)
        d = read_dxf(path)
        self.assertEqual(len(d["blocks"]), 2)
        self.assertTrue([q for q in d["blocks"][cp.pieces["front_l"].name]["lines"] if q["layer"] == "6"])
        self.assertEqual(d["piece_text"][cp.pieces["front_l"].name]["Fold"], "Y")

    def test_reader_accepts_lwpolyline(self):
        path = os.path.join(self.tmp.name, "lw.dxf")
        pairs = [(0, "SECTION"), (2, "BLOCKS"), (0, "BLOCK"), (8, "0"), (2, "P1"), (70, 0), (10, 0), (20, 0),
                 (0, "LWPOLYLINE"), (8, "1"), (90, 3), (70, 1), (10, 0), (20, 0), (10, 100), (20, 0), (10, 0), (20, 100),
                 (0, "ENDBLK"), (0, "ENDSEC"), (0, "EOF")]
        Path(path).write_text("\n".join(f"{c}\n{v}" for c, v in pairs) + "\n")
        d = read_dxf(path)
        np.testing.assert_allclose(d["blocks"]["P1"]["polylines"][0]["pts"], [[0, 0], [100, 0], [0, 100]])
        self.assertTrue(d["blocks"]["P1"]["polylines"][0]["closed"])

    def test_english_units(self):
        cp = compile_pattern(clean_skirt(), None, CompileProfile(units="ENGLISH"))
        path = os.path.join(self.tmp.name, "e.dxf")
        write_dxf(cp, path)
        d = read_dxf(path)
        self.assertEqual(d["units"], "ENGLISH")
        for pc in cp.pieces.values():
            cut = [q["pts"] for q in d["blocks"][pc.name]["polylines"] if q["layer"] == "1"][0]
            np.testing.assert_allclose(cut, pc.cutline.value, atol=0.01)

    def test_optional_ezdxf(self):
        res = ezdxf_crosscheck(self.path)
        if res is None:
            self.skipTest("ezdxf not installed (optional cross-check)")
        self.assertEqual(set(res["blocks"]), {pc.name for pc in self.cp.pieces.values()})


if __name__ == "__main__":
    unittest.main()
