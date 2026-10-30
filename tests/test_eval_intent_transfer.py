"""D-003: intent transfer from the matched GT seam for the seam census of free-form baselines."""
import unittest

import numpy as np

from sewable.core import Pattern, Stitch, seam_relations_from_stitches
from sewable.eval.baselines import baseline_graph
from sewable.eval.fixtures import clean_bodice, perturb_pattern, synthetic_garments
from sewable.eval.sewability import census_summary, intent_transfer, seam_rows, transfer_census_summary


def _gts():
    """Bodices, gathered skirts and one eased bodice with their declared (stitch-derived) graphs."""
    out = synthetic_garments(6, seed=1)
    p = clean_bodice(ease=0.03, ease_type="ease")
    out.append((p, seam_relations_from_stitches(p, provenance="harvested")))
    return out


def _as_baseline(p: Pattern) -> Pattern:
    """What a free-form loader yields: stitch pairs kept, intent undeclared."""
    for s in p.stitches:
        s.type, s.intent_source = "unknown", "none"
    return p


def _rename(p: Pattern, mapping) -> Pattern:
    """Rename panels, reverse their order and the stitch sides (so orientation cannot come from names or order)."""
    q = p.copy()
    q.panels = {mapping[k]: q.panels[k] for k in reversed(list(q.panels))}
    for k, pan in q.panels.items():
        pan.name = k
    for s in q.stitches:
        s.a, s.b = (mapping[s.b[0]], s.b[1]), (mapping[s.a[0]], s.a[1])
    return q


class IntentTransferTest(unittest.TestCase):
    def test_identity_equals_direct_evaluation(self):
        for p, g in _gts():
            q = p.copy()
            t, info = intent_transfer(q, p, g)
            self.assertEqual(info["n_gt_match"], len(p.stitches))
            direct = seam_rows(p, g)
            moved = seam_rows(q, t)
            self.assertEqual([r["status"] for r in moved], [r["status"] for r in direct])
            self.assertEqual([r["intent"] for r in moved], [r["intent"] for r in direct])
            self.assertTrue(all(r["intent_source"] == "gt_match" for r in moved))
            self.assertTrue(all(r["intent_source"] == "declared" for r in direct))
            for c in t.constraints:
                self.assertEqual((c.provenance, c.meta["source"]), ("derived", "gt_match"))
            self.assertEqual(t.validate_against(q), [])

    def test_fail_fraction_monotone_in_sigma(self):
        gts = _gts()
        fails = []
        for sigma in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            rows = []
            for i, (p, g) in enumerate(gts):
                for seed in range(12):
                    q = _as_baseline(perturb_pattern(p, sigma, seed=1000 * i + seed))
                    t, _ = intent_transfer(q, p, g)
                    rows += seam_rows(q, t, source="ff")
            s = transfer_census_summary(rows)
            self.assertGreater(s["n_gt_match"], 0.9 * len(rows))
            fails.append(s["frac_fail_transferred"])
        self.assertEqual(fails[0], 0.0)
        self.assertTrue(all(b >= a for a, b in zip(fails, fails[1:])), fails)
        self.assertGreater(fails[-1], 0.5)

    def test_ease_stays_ease_after_perturbation(self):
        p = clean_bodice(ease=0.03, ease_type="ease")
        g = seam_relations_from_stitches(p, provenance="harvested")
        gt_ease = {frozenset([tuple(c.args["a"]), tuple(c.args["b"])]): tuple(c.args["a"]) for c in g.by_type("ease")}
        self.assertEqual(len(gt_ease), 2)
        mapping = {"front": "P0", "back": "P1", "sleeve": "P2"}
        inv = {v: k for k, v in mapping.items()}
        for seed in range(5):
            q = _rename(_as_baseline(perturb_pattern(p, 1.0, seed=seed)), mapping)
            # baseline view: every seam seam_equal, intent missing
            self.assertTrue(all(r["intent_source"] == "unmatched" for r in seam_rows(q, baseline_graph(q))))
            t, _ = intent_transfer(q, p, g)
            eases = t.by_type("ease")
            self.assertEqual(len(eases), 2)
            for c in eases:
                a, b = (inv[c.args["a"][0]], c.args["a"][1]), (inv[c.args["b"][0]], c.args["b"][1])
                # the long (eased) side is the GT's declared `a` carried through the matching: the sleeve cap
                self.assertEqual(gt_ease[frozenset([a, b])], a)
                self.assertEqual(a[0], "sleeve")
                self.assertEqual(c.args["r_max"], 0.03)
            rows = seam_rows(q, t)
            self.assertEqual(sorted(r["intent"] for r in rows if r["intent_source"] == "gt_match").count("ease"), 2)

    def test_unmatched_and_summary(self):
        p, g = _gts()[0]
        q = _as_baseline(p.copy())
        # a stitch the GT does not have: front hem to back hem
        q.stitches.append(Stitch(("front", 0), ("back", 0), flip=False, type="unknown", intent_source="none"))
        t, info = intent_transfer(q, p, g)
        self.assertEqual(info["n_unmatched"], 1)
        c = t.seam_relation_for_stitch(("front", 0), ("back", 0))
        self.assertEqual((c.type, c.meta["source"], c.meta["intent_missing"]), ("seam_equal", "unmatched", True))
        s = census_summary(seam_rows(q, t))
        self.assertAlmostEqual(s["frac_unverifiable"], 1 / len(q.stitches))
        self.assertEqual(s["frac_intent_missing"], s["frac_unverifiable"])
        self.assertTrue(np.isfinite(s["frac_fail_transferred"]))
        # the GT arm has no transferred seams: the main number is undefined, not zero
        self.assertTrue(np.isnan(transfer_census_summary(seam_rows(p, g))["frac_fail_transferred"]))

    def test_unexplainable_band(self):
        rows = [{"intent_source": "gt_match", "status": "fail", "ratio": r} for r in (0.0, 0.05, 0.085, 0.095, 0.10, 0.5)]
        self.assertAlmostEqual(transfer_census_summary(rows)["frac_unexplainable"], 2 / 6)


if __name__ == "__main__":
    unittest.main()
