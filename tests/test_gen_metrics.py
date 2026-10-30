import unittest

import numpy as np

from sewable.core import Constraint, ConstraintGraph
from sewable.gen.metrics import aggregate_pr, constraint_pr, geometry_delta
from sewable.gen.synth_data import make_sample


def _copy(g):
    return ConstraintGraph.from_json(g.to_json())


class ConstraintPRTest(unittest.TestCase):
    def setUp(self):
        self.s = make_sample("bodice_full", 3)
        self.gt = self.s["graph"]

    def test_identical_graphs(self):
        r = constraint_pr(_copy(self.gt), self.gt)
        self.assertEqual(r["overall"]["precision"], 1.0)
        self.assertEqual(r["overall"]["recall"], 1.0)
        self.assertEqual(r["overall"]["f1"], 1.0)
        for t, v in r["per_type"].items():
            self.assertEqual((v["precision"], v["recall"]), (1.0, 1.0), t)
        self.assertIsNone(r["solvable"])

    def test_one_dropped_one_spurious(self):
        pred = _copy(self.gt)
        n = len(pred.constraints)
        dropped = next(c for c in pred.constraints if c.type == "mirror")
        pred.constraints.remove(dropped)
        pred.add(Constraint("fold", {"panel": "front_r", "edge": 0}, "predicted"))
        r = constraint_pr(pred, self.gt)
        o = r["overall"]
        self.assertEqual((o["tp"], o["n_pred"], o["n_gt"]), (n - 1, n, n))
        self.assertAlmostEqual(o["precision"], (n - 1) / n)
        self.assertAlmostEqual(o["recall"], (n - 1) / n)
        m = r["per_type"]["mirror"]
        self.assertEqual((m["tp"], m["n_pred"], m["n_gt"]), (2, 2, 3))
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertEqual(m["precision"], 1.0)
        f = r["per_type"]["fold"]
        self.assertEqual((f["tp"], f["n_pred"], f["n_gt"], f["precision"], f["recall"]), (0, 1, 0, 0.0, 1.0))

    def test_tolerances_and_direction(self):
        gt = ConstraintGraph()
        gt.add(Constraint("ease", {"a": ("s", 1), "b": ("f", 2), "r_max": 0.05}, "harvested"))
        gt.add(Constraint("seam_equal", {"a": ("x", 0), "b": ("y", 0)}, "harvested"))
        pred = ConstraintGraph()
        pred.add(Constraint("ease", {"a": ("s", 1), "b": ("f", 2), "r_max": 0.06}, "predicted"))
        pred.add(Constraint("seam_equal", {"a": ("y", 0), "b": ("x", 0)}, "predicted"))   # order-free
        self.assertEqual(constraint_pr(pred, gt)["overall"]["recall"], 1.0)
        rev = ConstraintGraph()
        rev.add(Constraint("ease", {"a": ("f", 2), "b": ("s", 1), "r_max": 0.05}, "predicted"))
        self.assertEqual(constraint_pr(rev, gt)["per_type"]["ease"]["tp"], 0)          # long side matters
        self.assertEqual(constraint_pr(rev, gt, directed=False)["per_type"]["ease"]["tp"], 1)
        far = ConstraintGraph()
        far.add(Constraint("ease", {"a": ("s", 1), "b": ("f", 2), "r_max": 0.2}, "predicted"))
        self.assertEqual(constraint_pr(far, gt)["per_type"]["ease"]["tp"], 0)

    def test_derived_predictions_do_not_count_and_panel_map(self):
        pred = _copy(self.gt)
        for c in pred.constraints:
            if c.type == "grain":
                c.provenance = "derived"
        r = constraint_pr(pred, self.gt)
        self.assertEqual(r["per_type"]["grain"]["tp"], 0)
        self.assertEqual(r["excluded_pred"], 6)
        renamed = ConstraintGraph()
        renamed.add(Constraint("fold", {"panel": "P0", "edge": 2}, "predicted"))
        gt = ConstraintGraph()
        gt.add(Constraint("fold", {"panel": "front", "edge": 2}, "harvested"))
        self.assertEqual(constraint_pr(renamed, gt, panel_map={"P0": "front"})["overall"]["f1"], 1.0)

    def test_aggregate(self):
        a = constraint_pr(_copy(self.gt), self.gt)
        b = constraint_pr(ConstraintGraph(), self.gt)
        agg = aggregate_pr([a, b])
        self.assertEqual(agg["n_garments"], 2)
        self.assertAlmostEqual(agg["overall"]["recall"], 0.5)
        self.assertEqual(agg["overall"]["precision"], 1.0)


class GeometryDeltaTest(unittest.TestCase):
    def test_identical_and_shifted(self):
        p = make_sample("bodice_half", 1)["pattern"]
        r = geometry_delta(p, p.copy())
        self.assertAlmostEqual(r["mean_rms_mm"], 0.0, places=9)
        q = p.copy()
        for pan in q.panels.values():
            pan.vertices += np.array([3.0, 4.0])
            pan.sync_edges()
        self.assertAlmostEqual(geometry_delta(q, p)["mean_rms_mm"], 5.0, places=6)

    def test_matching_by_area_when_names_differ(self):
        p = make_sample("dart_skirt", 2)["pattern"]
        q = p.copy()
        q.panels = {("A" if n == "skirt_front" else "B"): pan for n, pan in q.panels.items()}
        r = geometry_delta(q, p)
        self.assertEqual(r["panel_map"], {"A": "skirt_front", "B": "skirt_back"})
        self.assertAlmostEqual(r["mean_rms_mm"], 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
