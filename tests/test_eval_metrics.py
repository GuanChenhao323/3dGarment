import unittest

import numpy as np

from sewable.core import Pattern, Stitch
from sewable.core.synth import gathered_skirt
from sewable.eval.fixtures import clean_bodice, perturb_pattern
from sewable.eval.metrics import chamfer_3d, coverage, panel_iou_cd, polygon_iou, stitch_f1


def _rename(p: Pattern, mapping):
    """Rename panels and reverse their dict order (stitches remapped) -> tests name/order independence."""
    q = p.copy()
    panels = {}
    for old in reversed(list(q.panels)):
        pan = q.panels[old]
        pan.name = mapping[old]
        panels[mapping[old]] = pan
    q.panels = panels
    for s in q.stitches:
        s.a = (mapping[s.a[0]], s.a[1])
        s.b = (mapping[s.b[0]], s.b[1])
    q.stitches = list(reversed(q.stitches))
    return q


def _scale_panel(p: Pattern, name: str, f: float) -> Pattern:
    q = p.copy()
    pan = q.panels[name]
    c = pan.vertices.mean(axis=0)
    pan.vertices = c + f * (pan.vertices - c)
    for e in pan.edges:
        for k in range(1, len(e.pts) - 1):
            e.pts[k] = c + f * (e.pts[k] - c)
    pan.sync_edges()
    return q


class PolygonIoUTest(unittest.TestCase):
    def test_offset_squares(self):
        a = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
        b = a + [50, 0]
        self.assertAlmostEqual(polygon_iou(a, b, res_mm=1.0), 1 / 3, delta=0.01)

    def test_nonconvex_l_shape(self):
        L = np.array([[0, 0], [100, 0], [100, 50], [50, 50], [50, 100], [0, 100]], float)  # area 7500
        sq = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
        self.assertAlmostEqual(polygon_iou(L, sq, res_mm=1.0), 0.75, delta=0.01)
        self.assertEqual(polygon_iou(L, L), 1.0)


class PanelMetricsTest(unittest.TestCase):
    def setUp(self):
        self.p = clean_bodice()

    def test_identical(self):
        m = panel_iou_cd(self.p, self.p)
        self.assertEqual(m["iou_mean"], 1.0)
        self.assertAlmostEqual(m["cd_mm_mean"], 0.0, places=9)
        self.assertEqual(m["panel_count_acc"], 1.0)
        self.assertEqual(m["edge_count_acc"], 1.0)
        s = stitch_f1(self.p, self.p, matching=m)
        self.assertEqual((s["precision"], s["recall"], s["f1"]), (1.0, 1.0, 1.0))

    def test_permuted_and_renamed_panels(self):
        q = _rename(self.p, {"front": "P2", "back": "P0", "sleeve": "P1"})
        m = panel_iou_cd(q, self.p)
        pairs = {a: b for a, b, _ in m["matching"]["pairs"]}
        self.assertEqual(pairs, {"P2": "front", "P0": "back", "P1": "sleeve"})
        self.assertEqual(m["iou_mean"], 1.0)
        self.assertEqual(stitch_f1(q, self.p)["f1"], 1.0)

    def test_scaled_panel_drops_iou(self):
        q = _scale_panel(self.p, "sleeve", 1.1)
        m = panel_iou_cd(q, self.p)
        row = next(r for r in m["per_panel"] if r["gt"] == "sleeve")
        self.assertAlmostEqual(row["iou"], 1 / 1.21, delta=0.02)
        self.assertGreater(row["cd_mm"], 1.0)
        self.assertLess(m["iou_mean"], 1.0)
        others = [r["iou"] for r in m["per_panel"] if r["gt"] != "sleeve"]
        self.assertEqual(others, [1.0, 1.0])

    def test_noise_monotone(self):
        ious = [panel_iou_cd(perturb_pattern(self.p, s, seed=1), self.p)["iou_mean"] for s in (0.5, 4.0, 16.0)]
        self.assertGreater(ious[0], ious[1])
        self.assertGreater(ious[1], ious[2])

    def test_missing_panel(self):
        q = self.p.copy()
        del q.panels["sleeve"]
        q.stitches = [s for s in q.stitches if "sleeve" not in (s.a[0], s.b[0])]
        m = panel_iou_cd(q, self.p)
        self.assertEqual(m["panel_count_acc"], 0.0)
        self.assertAlmostEqual(m["iou_mean"], 2 / 3)
        self.assertEqual(m["matching"]["unmatched_gt"], ["sleeve"])
        s = stitch_f1(q, self.p)
        self.assertEqual(s["precision"], 1.0)
        self.assertAlmostEqual(s["recall"], 2 / 5)

    def test_stitch_drop_and_wrong(self):
        q = self.p.copy()
        q.stitches = q.stitches[1:]
        s = stitch_f1(q, self.p)
        self.assertEqual(s["precision"], 1.0)
        self.assertAlmostEqual(s["recall"], 0.8)
        self.assertAlmostEqual(s["f1"], 2 * 0.8 / 1.8)
        r = self.p.copy()
        r.stitches[0] = Stitch(("front", 0), ("back", 0))  # hem to hem: wrong
        s = stitch_f1(r, self.p)
        self.assertAlmostEqual(s["precision"], 0.8)
        self.assertAlmostEqual(s["recall"], 0.8)

    def test_arc_panels(self):
        p = gathered_skirt()
        m = panel_iou_cd(p, p)
        self.assertEqual(m["iou_mean"], 1.0)


class Chamfer3DAndCoverageTest(unittest.TestCase):
    def test_chamfer_3d(self):
        g = np.stack(np.meshgrid(np.arange(5) * 10.0, np.arange(5) * 10.0, [0.0]), -1).reshape(-1, 3)
        self.assertEqual(chamfer_3d(g, g), 0.0)
        self.assertAlmostEqual(chamfer_3d(g, g + [0, 0, 1.0]), 1.0)
        self.assertAlmostEqual(chamfer_3d([[0, 0, 0]], [[3, 4, 0]]), 5.0)
        self.assertAlmostEqual(chamfer_3d([[0, 0, 0]], [[3, 4, 0]], reduction="sum"), 10.0)
        self.assertAlmostEqual(chamfer_3d(np.stack([g + 100, g]), g), 0.0)  # (frames, N, 3): last frame

    def test_coverage(self):
        def fn(d):
            if d == 3:
                raise RuntimeError("template cannot express this")
            return {"representable": d % 2 == 0, "valid": d != 4} if d < 5 else True
        c = coverage(range(8), fn)
        self.assertEqual(c["n"], 8)
        self.assertEqual(c["n_representable"], 3 + 3)  # 0, 2, 4 + 5, 6, 7
        self.assertEqual(c["n_valid"], 2)               # 0, 2 (4 invalid, 5-7 unknown validity)
        self.assertIn("RuntimeError", c["rows"][3]["error"])
        lo, hi = c["coverage_ci"]
        self.assertLess(lo, c["coverage"])
        self.assertGreater(hi, c["coverage"])


if __name__ == "__main__":
    unittest.main()
