import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact
from tests.test_stitch_program import panels

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_generated_correspondence import EPS_MM, inspect, options


class Correspondence(unittest.TestCase):
    def test_joint_choices_equal_exhaustive_rectangular_assignments(self):
        rng = np.random.default_rng(117)
        for n, m in itertools.product(range(1, 5), repeat=2):
            for _ in range(8):
                c = rng.integers(0, 3, size=(n, m))
                choices = {}
                for assignment in itertools.permutations(range(max(n, m)), n):
                    key = tuple(j if j < m else None for j in assignment)
                    choices[key] = sum(
                        c[i, j] for i, j in enumerate(key) if j is not None
                    )
                opt = min(choices.values())
                admissible = [a for a, v in choices.items() if v <= opt + EPS_MM]
                _, possible = options(c)
                for i, k in itertools.product(range(n), repeat=2):
                    self.assertEqual(
                        set(possible(i, k)), {(a[i], a[k]) for a in admissible}
                    )

    def test_same_cost_permutation_can_change_matches(self):
        g = panels()
        third = {**g["panels"][0], "name": "c"}
        g["panels"].append(third)
        g["meta"]["n_panels"] = 3
        for i, panel in enumerate(g["panels"]):
            panel["place"] = [i * 100, 0, 0, 0, 0, 0]
        pred = text_to_pattern(compact(g))[0]
        g["constraints"] = [["seam_equal", a, b] for a, b, _ in g["stitches"]]
        gt, graph, _ = text_to_pattern(compact(g), provenance="harvested")
        row, _ = inspect(pred, gt, graph)
        self.assertEqual(row["ambiguous"], 3)
        self.assertEqual(row["base_matches"], 3)
        self.assertEqual(row["reverse_matches"], 0)
        self.assertEqual(row["placement_matches"], 3)
        gt.panels = dict(reversed(gt.panels.items()))
        rev, _ = inspect(pred, gt, graph)
        self.assertEqual(rev["placement_matches"], 3)
        self.assertEqual(rev["base_unmatched_ambiguous"], 3)

    def test_unattainable_individual_panel_choices_are_not_combined(self):
        _, possible = options(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]))
        self.assertEqual(set(possible(0, 1)), {(0, 1), (1, 2)})

    def test_renaming_and_cyclic_starts_preserve_topology(self):
        from audit_generated_topology import compare

        raw = panels()
        g = text_to_pattern(compact(raw))[0]
        raw["panels"][0]["name"] = "renamed"
        for stitch in raw["stitches"]:
            stitch[0] = ["renamed", (stitch[0][1] + 1) % 4]
        p = text_to_pattern(compact(raw))[0]
        row = compare(p, g)
        self.assertEqual(row["first_difference"], "none")
        self.assertFalse(row["identical_edge_pairs"])
        p.stitches[0].flip = not p.stitches[0].flip
        self.assertEqual(compare(p, g)["first_difference"], "flip")

    def test_wrong_pairing_with_same_counts(self):
        from audit_generated_topology import compare

        raw = panels()
        g = text_to_pattern(compact(raw))[0]
        raw["stitches"][0][0], raw["stitches"][1][0] = (
            raw["stitches"][1][0],
            raw["stitches"][0][0],
        )
        p = text_to_pattern(compact(raw))[0]
        row = compare(p, g)
        self.assertEqual(row["first_difference"], "sewn_edge_order")
        self.assertTrue(row["same_adjacency"])
        self.assertFalse(row["same_order"])

    def test_reverse_gather_is_retained_in_directed_score(self):
        from audit_directed_seams import measure

        from sewable.check import check_pattern

        g = panels()
        for v in g["panels"][0]["verts"]:
            v[0] *= 1.25
        ops = [
            ["gather", ["b", 0], ["a", 0], 1.25],
            ["seam_equal", ["b", 1], ["a", 1]],
            ["gather", ["a", 2], ["b", 2], 1.25],
        ]
        p, graph, _ = text_to_pattern(
            compact({**g, "constraints": ops}), provenance="harvested"
        )
        row = measure(p, ops, check_pattern(p, graph).to_json())
        self.assertEqual(row["n"], 3)
        self.assertEqual(row["legacy_fail"], 0)
        self.assertEqual(row["directed_only"], 1)
        self.assertEqual(row["gather_over"], 1)
        self.assertEqual(row["reversed_over"], 1)

    def test_count_control_never_repairs_pairing_or_missing_fields(self):
        from audit_generated_counts import acceptance

        g = panels()
        self.assertEqual(acceptance(compact(g)), "strict")
        g["meta"]["n_stitches"] = 1
        self.assertEqual(acceptance(compact(g)), "counts_only")
        g["stitches"].append(g["stitches"][0])
        self.assertEqual(acceptance(compact(g)), "rejected")
        g["stitches"].pop()
        del g["meta"]["n_stitches"]
        self.assertEqual(acceptance(compact(g)), "rejected")
