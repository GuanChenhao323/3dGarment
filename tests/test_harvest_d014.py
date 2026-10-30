"""D-014 / D-015 harvest rules: per-pair label-noise filter and removal of mirrors the program output breaks."""
import unittest

from sewable.core import Constraint, ConstraintGraph, seam_relations_from_stitches
from sewable.core.synth import bodice_with_sleeves, inject_seam_error
from sewable.harvest.reinstantiate import UNCERTAIN_PAIR_MM, apply_label_noise_filter, drop_inexact_mirrors


class LabelNoiseFilterTest(unittest.TestCase):
    def setUp(self):
        self.p = bodice_with_sleeves()
        self.g = seam_relations_from_stitches(self.p, provenance="harvested")
        for c in self.g.constraints:
            c.meta["program_factor_unexplained"] = True

    def test_only_pairs_beyond_fail_level_become_uncertain(self):
        k = self.g.constraints[0].meta["stitch"]
        q = inject_seam_error(self.p, k, UNCERTAIN_PAIR_MM + 3.0)
        n = apply_label_noise_filter(q, self.g)
        flagged = [c for c in self.g.constraints if c.meta.get("intent_uncertain")]
        self.assertGreaterEqual(n, 1)
        self.assertIn(self.g.constraints[0], flagged)
        self.assertEqual(len(flagged), n)
        for c in self.g.constraints:                     # the type is never changed by the filter
            self.assertEqual(c.type, "seam_equal")

    def test_small_error_keeps_target_and_is_idempotent(self):
        k = self.g.constraints[0].meta["stitch"]
        q = inject_seam_error(self.p, k, 1.5)            # family A: 0.5-3 mm stays a training target
        self.assertEqual(apply_label_noise_filter(q, self.g), 0)
        self.assertEqual(apply_label_noise_filter(q, self.g), 0)

    def test_unexplained_flag_required(self):
        for c in self.g.constraints:
            c.meta.pop("program_factor_unexplained")
        q = inject_seam_error(self.p, self.g.constraints[0].meta["stitch"], 10.0)
        self.assertEqual(apply_label_noise_filter(q, self.g), 0)


class InexactMirrorTest(unittest.TestCase):
    def test_mirror_broken_in_program_output_is_dropped(self):
        p = bodice_with_sleeves()
        names = list(p.panels)
        g = ConstraintGraph()
        # two unrelated panels declared mirrors: the "program output" does not satisfy it
        g.add(Constraint("mirror", {"panel_a": names[0], "panel_b": names[1], "axis": {"point": [0, 0], "dir": [0, 1]}},
                         "harvested", id="h:0"))
        n = drop_inexact_mirrors(p, g)
        self.assertEqual(n, 1)
        self.assertEqual(g.by_type("mirror"), [])
        self.assertEqual(g.meta["dropped_mirror_inexact"][0]["panel_a"], names[0])


if __name__ == "__main__":
    unittest.main()
