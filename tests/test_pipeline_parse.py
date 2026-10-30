import json
import os
import tempfile
import unittest

import numpy as np

from sewable.core import Pattern, UnitError
from sewable.core.synth import bodice_with_sleeves, gathered_skirt
from sewable.pipeline.fixtures import tank_top
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.parse import (load_any, detect_format, pattern_to_patterngsl, read_dxf_minimal, fit_cubic,
                                    _abs_to_rel)


def sewable_bodice():
    # default bodice_with_sleeves() is not sewable (cap vs armhole); these parameters are (agents C/S/G)
    return bodice_with_sleeves(body_w=150, shoulder_x=130, neck_x=60)


def to_garmentcode_spec(p: Pattern) -> dict:
    """Minimal GarmentCode spec (cm, relative curvature) for lines / quadratic / cubic edges."""
    panels = {}
    for name, pan in p.panels.items():
        edges = []
        for e, (i, j) in zip(pan.edges, pan.endpoints):
            ej = {"endpoints": [int(i), int(j)]}
            if e.kind == "quadratic":
                ej["curvature"] = {"type": "quadratic", "params": [_abs_to_rel(e.start, e.end, e.pts[1])]}
            elif e.kind == "cubic":
                ej["curvature"] = {"type": "cubic", "params": [_abs_to_rel(e.start, e.end, e.pts[1]),
                                                               _abs_to_rel(e.start, e.end, e.pts[2])]}
            elif e.kind != "line":
                raise ValueError(e.kind)
            edges.append(ej)
        pj = {"vertices": (pan.vertices / 10.0).tolist(), "edges": edges}
        if pan.placement:
            pj["translation"] = [t / 10.0 for t in pan.placement["translation"]]
            pj["rotation"] = list(pan.placement["rotation"])
        panels[name] = pj
    st = [[{"panel": s.a[0], "edge": int(s.a[1])}, {"panel": s.b[0], "edge": int(s.b[1])}] for s in p.stitches]
    return {"pattern": {"panels": panels, "stitches": st}, "properties": {"units_in_meter": 100, "curvature_coords": "relative"}}


class ParseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _areas(self, p):
        return {n: abs(pan.area()) for n, pan in p.panels.items()}

    def test_gslm_lite_roundtrip(self):
        p = sewable_bodice()
        f = os.path.join(self.tmp, "b.pattern.json")
        p.save(f)
        self.assertEqual(detect_format(f), "gslm-lite")
        q = load_any(f)
        self.assertEqual(q.meta["parse"]["source_format"], "gslm-lite")
        self.assertEqual(len(q.stitches), len(p.stitches))
        for n, a in self._areas(p).items():
            self.assertAlmostEqual(a, abs(q.panels[n].area()), delta=1e-3 * a)
        self.assertTrue(q.meta["parse"]["sha256"])

    def test_garmentcode_spec(self):
        p = tank_top()
        f = os.path.join(self.tmp, "tank_specification.json")
        with open(f, "w") as fh:
            json.dump(to_garmentcode_spec(p), fh)
        self.assertEqual(detect_format(f), "garmentcode")
        q = load_any(f)
        self.assertEqual(q.meta["source"], "garmentcode")
        for n, a in self._areas(p).items():
            self.assertAlmostEqual(a, abs(q.panels[n].area()), delta=1e-6 * a)   # cm -> mm
        self.assertEqual([s.flip for s in q.stitches], [s.flip for s in p.stitches])  # derived from placement
        self.assertEqual({s.flip_source for s in q.stitches}, {"placement"})

    def test_patterngsl_exact_and_sampled(self):
        p = sewable_bodice()
        d = pattern_to_patterngsl(p, scale=0.02, units="cm")
        self.assertEqual(detect_format(d), "patterngsl")
        q = load_any(d)
        self.assertEqual(q.meta["parse"]["source_format"], "patterngsl")
        self.assertEqual([(tuple(s.a), tuple(s.b), s.flip) for s in q.stitches],
                         [(tuple(s.a), tuple(s.b), s.flip) for s in p.stitches])
        for n, a in self._areas(p).items():
            self.assertAlmostEqual(a, abs(q.panels[n].area()), delta=1e-6 * a)
            self.assertAlmostEqual(p.panels[n].placement["translation"][2], q.panels[n].placement["translation"][2], 6)
        # lossy variant: curves as N_s edge-relative samples, fitted back with a cubic
        d2 = pattern_to_patterngsl(p, curves_as_samples=True, num_samples=8)
        d2["stitches"] = [[s["a"], s["b"]] for s in d2["stitches"]]      # bare index pairs, no flip
        q2 = load_any(d2)
        for n, a in self._areas(p).items():
            self.assertAlmostEqual(a, abs(q2.panels[n].area()), delta=5e-3 * a)
        self.assertLess(max(q2.meta["curve_fit_error_mm"].values()), 0.5)
        self.assertEqual({s.flip_source for s in q2.stitches}, {"placement"})

    def test_ccw_normalisation_keeps_seam_correspondence(self):
        p = tank_top()
        d = p.to_json()
        # reverse the back panel loop in the file (CW input)
        bj = d["panels"]["back"]
        n = len(bj["edges"])
        bj["edges"] = [{"type": "line", "endpoints": [e["endpoints"][1], e["endpoints"][0]], "role": e["role"]}
                       for e in reversed(bj["edges"])]
        remap = {old: n - 1 - old for old in range(n)}
        for s in d["stitches"]:
            for side in ("a", "b"):
                if s[side][0] == "back":
                    s[side] = ["back", remap[s[side][1]]]
            s["flip"] = not s["flip"]       # one side reversed -> pairing toggles
            s["flip_source"] = "declared"
        q = load_any(d)
        self.assertIn("back", q.meta["parse"]["reversed_panels"])
        self.assertGreater(q.panels["back"].area(), 0)
        m0, m1 = mesh_pattern(p, 40.0), mesh_pattern(q, 40.0)
        for k in range(len(p.stitches)):
            for side in (0, 1):
                a = m0.rest_2d[m0.seam_pairs[k][:, side]]
                b = m1.rest_2d[m1.seam_pairs[k][:, side]]
                np.testing.assert_allclose(a, b, atol=1e-6)

    def test_unit_assertion(self):
        d = tank_top().to_json()
        for pj in d["panels"].values():
            pj["vertices"] = (np.asarray(pj["vertices"]) * 100.0).tolist()   # metres-as-mm mistake
        with self.assertRaises(UnitError):
            load_any(d)

    def test_fit_cubic(self):
        t = np.linspace(0, 1, 12)
        P = np.stack([100 * t, 30 * np.sin(np.pi * t)], 1)
        cur, err = fit_cubic(P)
        self.assertLess(err, 1.5)   # a cubic cannot represent a sine half-wave exactly


class DXFTest(unittest.TestCase):
    def _compiled_dxf(self, p):
        try:
            from sewable.compile import compile_pattern, write_dxf
            from sewable.core import seam_relations_from_stitches
        except ImportError:
            self.skipTest("sewable.compile not available")
        tmp = tempfile.mkdtemp()
        f = os.path.join(tmp, "x.dxf")
        write_dxf(compile_pattern(p, seam_relations_from_stitches(p)), f)
        return f

    def test_compile_written_dxf(self):
        for p in (sewable_bodice(), gathered_skirt()):
            f = self._compiled_dxf(p)
            q = load_any(f)
            self.assertEqual(q.meta["parse"]["source_format"], "dxf")
            self.assertEqual(q.meta["stitches"], "unknown")          # DXF carries no stitch information
            self.assertEqual(q.stitches, [])
            self.assertEqual(set(q.panels), set(p.panels))
            for n, pan in p.panels.items():
                self.assertAlmostEqual(abs(pan.area()), abs(q.panels[n].area()), delta=2e-3 * abs(pan.area()))
                np.testing.assert_allclose(pan.bbox(), q.panels[n].bbox(), atol=0.5)
                self.assertEqual(q.panels[n].meta["dxf_boundary"], "sew_line(14)")
            self.assertEqual(q.panels[next(iter(p.panels))].placement.get("translation"),
                             p.panels[next(iter(p.panels))].placement.get("translation") or None)
            # the minimal fallback reader parses the same file
            d = read_dxf_minimal(f)
            self.assertEqual({k for k, b in d["blocks"].items() if any(pl[0] == "14" for pl in b["polylines"])},
                             set(p.panels))

    def test_minimal_reader_hand_written(self):
        V = np.array([[0, 0], [300, 0], [300, 200], [0, 200]], float)
        lines = ["0", "SECTION", "2", "ENTITIES", "0", "LWPOLYLINE", "8", "1", "90", "4", "70", "1"]
        for x, y in V:
            lines += ["10", f"{x:.2f}", "20", f"{y:.2f}"]
        lines += ["0", "ENDSEC", "0", "EOF"]
        f = os.path.join(tempfile.mkdtemp(), "plain.dxf")
        with open(f, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        q = load_any(f)
        self.assertEqual(len(q.panels), 1)
        pan = next(iter(q.panels.values()))
        self.assertAlmostEqual(pan.area(), 60000.0, delta=1e-6)
        self.assertEqual(len(pan.edges), 4)


if __name__ == "__main__":
    unittest.main()
