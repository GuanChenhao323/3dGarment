import math
import unittest

from sewable.core import load_garmentcode
from sewable.core.synth import inject_seam_error
from sewable.harvest.consistency import check_consistency
from sewable.harvest.reinstantiate import fallback_graph, harvest_design
from sewable.harvest.stub import FakePygarment, NEUTRAL_BODY, sample_design

KINDS = ("shirt", "gathered_skirt", "dart_skirt")


def _harvest(kind):
    return harvest_design(sample_design(kind), dict(NEUTRAL_BODY), pygarment=FakePygarment(), name=kind)


class ConsistencyTest(unittest.TestCase):
    def test_passes_on_synthetic_garments(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                p, g = _harvest(kind)
                r = check_consistency(p, g, tol_mm=0.5)
                self.assertTrue(r["all_pass"], r["failed_ids"])
                self.assertTrue(r["structurally_valid"], r["structural_problems"])
                self.assertEqual(r["coverage"], 1.0)
                self.assertEqual(r["coverage_harvested"], 1.0)
                self.assertLess(r["max_residual_mm"], 1e-3)
                self.assertEqual(r["n_pass"] + r["n_skip"], r["n_constraints"])
                types = {it["type"] for it in r["per_constraint"]}
                self.assertTrue({"seam_equal", "dimension"} <= types)

    def test_fails_with_injected_seam_error(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                p, g = _harvest(kind)
                # a stitched seam_equal between straight edges of two different panels (not a dart self-stitch,
                # where moving the shared apex would lengthen both legs)
                target = None
                for c in g.by_type("seam_equal"):
                    if (p.edge(c.args["a"]).kind == "line" and p.edge(c.args["b"]).kind == "line" and "stitch" in c.meta
                            and c.args["a"][0] != c.args["b"][0]):
                        target = c
                        break
                self.assertIsNotNone(target)
                k = target.meta["stitch"]
                q = inject_seam_error(p, k, 4.0)
                r = check_consistency(q, g, tol_mm=0.5)
                self.assertFalse(r["all_pass"])
                self.assertIn(target.id, r["failed_ids"])
                item = [it for it in r["per_constraint"] if it["id"] == target.id][0]
                self.assertAlmostEqual(item["residual_mm"], 4.0, places=3)

    def test_mirror_detects_broken_symmetry(self):
        p, g = _harvest("shirt")
        m = g.by_type("mirror")[0]
        q = p.copy()
        q.panels[m.args["panel_b"]].vertices[0] += [3.0, 0.0]
        q.panels[m.args["panel_b"]].sync_edges()
        r = check_consistency(q, g)
        self.assertIn(m.id, r["failed_ids"])

    def test_dart_with_wrong_apex_fails(self):
        p, g = _harvest("dart_skirt")
        d = g.by_type("dart")[0]
        d.args["apex"] = (d.args["apex"][0], 0)
        r = check_consistency(p, g)
        self.assertIn(d.id, r["failed_ids"])
        self.assertEqual([it for it in r["per_constraint"] if it["id"] == d.id][0]["residual_mm"], "inf")

    def test_fallback_marks_unknown_intent(self):
        fake = FakePygarment()
        design = sample_design("shirt")
        spec = fake.build_spec(design, NEUTRAL_BODY)
        p = load_garmentcode(spec)
        g = fallback_graph(p, design)
        self.assertEqual(g.validate_against(p), [])
        self.assertTrue(all(c.provenance == "derived" and c.id.startswith("d:") for c in g.constraints))
        self.assertEqual(g.meta["mode"], "fallback")
        # sleeve-cap ease is invisible without the program: flagged, and it fails as a plain seam
        flagged = [c for c in g.constraints if c.meta.get("intent_missing")]
        self.assertEqual(len(flagged), 4)
        r = check_consistency(p, g)
        self.assertEqual(set(r["failed_ids"]), {c.id for c in flagged})

    def test_fallback_gather_from_declared_ruffle(self):
        fake = FakePygarment()
        design = sample_design("gathered_skirt")
        p = load_garmentcode(fake.build_spec(design, NEUTRAL_BODY))
        g = fallback_graph(p, design)
        gathers = g.by_type("gather")
        self.assertEqual(len(gathers), 2)
        for c in gathers:
            self.assertEqual(c.meta["declared_param"], "skirt.ruffle")
            self.assertGreater(p.edge(c.args["a"]).length(), p.edge(c.args["b"]).length())
        self.assertTrue(check_consistency(p, g)["all_pass"])


if __name__ == "__main__":
    unittest.main()
