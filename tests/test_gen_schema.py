import json
import random
import unittest

import numpy as np

from sewable.core import ConstraintGraph, Constraint, seam_relations_from_stitches
from sewable.core.geometry import Arc
from sewable.core.synth import bodice_with_sleeves, gathered_skirt
from sewable.gen.metrics import constraint_pr
from sewable.gen.schema import (CONSTRAINT_TOKENS, constraints_text, geometry_text, is_rejected, json_schema,
                                pattern_to_text, text_to_pattern, token_stats, estimate_tokens)
from sewable.gen.synth_data import FAMILIES, make_sample


def _samples():
    out = []
    for fam in FAMILIES:
        for seed in (0, 1, 2):
            out.append(make_sample(fam, seed, seed))
    p = bodice_with_sleeves(ease=0.03, ease_type="ease")
    for s in p.stitches:
        if s.type == "ease":
            s.meta["r_max"] = 0.05
    out.append({"id": "core-bodice", "pattern": p, "graph": seam_relations_from_stitches(p, provenance="harvested")})
    q = gathered_skirt()
    for s in q.stitches:
        s.meta["ratio"] = 1.5
    out.append({"id": "core-skirt", "pattern": q, "graph": seam_relations_from_stitches(q, provenance="harvested")})
    return out


def _stitch_set(p):
    return {(tuple(s.a), tuple(s.b), bool(s.flip)) for s in p.stitches}


class SchemaRoundTripTest(unittest.TestCase):
    def assert_same_geometry(self, p, q, tol=0.5 + 1e-9):
        self.assertEqual(set(p.panels), set(q.panels))
        for n, a in p.panels.items():
            b = q.panels[n]
            self.assertEqual([e.kind for e in a.edges], [e.kind for e in b.edges], n)
            self.assertLessEqual(np.abs(a.vertices - b.vertices).max(), tol, n)
            for ea, eb in zip(a.edges, b.edges):
                for pa, pb in zip(ea.pts, eb.pts):
                    self.assertLessEqual(np.abs(pa - pb).max(), tol, f"{n} {ea.kind}")
                if isinstance(ea, Arc):   # v2 sagitta item (D-042): same arc midpoint and length, not the same radius
                    self.assertIsInstance(eb, Arc)
                    self.assertLessEqual(np.abs(ea.point(0.5) - eb.point(0.5)).max(), 1.5, n)
                    self.assertLessEqual(abs(ea.length() - eb.length()), 1.3, n)
            self.assertEqual(a.roles, b.roles)

    def test_round_trip_preserves_everything(self):
        for s in _samples():
            p, g = s["pattern"], s["graph"]
            self.assertEqual(g.validate_against(p), [], s["id"])
            text = pattern_to_text(p, g)
            q, h, problems = text_to_pattern(text)
            self.assertEqual(problems, [], s["id"])
            self.assertFalse(q.meta["rejected"])
            self.assertEqual(len(q.panels), len(p.panels))
            self.assert_same_geometry(p, q)
            self.assertEqual(_stitch_set(q), _stitch_set(p), s["id"])
            self.assertEqual(h.summary(), g.summary(), s["id"])
            pr = constraint_pr(h, g)
            self.assertEqual(pr["overall"]["precision"], 1.0, s["id"])
            self.assertEqual(pr["overall"]["recall"], 1.0, s["id"])
            self.assertTrue(all(c.provenance == "predicted" and c.id.startswith("p:") for c in h.constraints))
            # stitch intent comes from the declared seam relation
            for st in q.stitches:
                rel = h.seam_relation_for_stitch(st.a, st.b)
                self.assertEqual(st.type, {"seam_equal": "plain", "ease": "ease", "gather": "gather"}[rel.type])
            # placement survives (rounded to mm / degree)
            for n, a in p.panels.items():
                if a.placement.get("translation"):
                    np.testing.assert_allclose(q.panels[n].placement["translation"], a.placement["translation"], atol=0.5)
            # idempotent text
            self.assertEqual(pattern_to_text(q, h), text)

    def test_numeric_args_survive_rounding(self):
        s = make_sample("gathered", 3)
        q, h, _ = text_to_pattern(pattern_to_text(s["pattern"], s["graph"]))
        r_gt = s["graph"].by_type("gather")[0].args["r"]
        self.assertAlmostEqual(h.by_type("gather")[0].args["r"], r_gt, places=3)
        d = h.by_type("dimension")[0]
        self.assertEqual(d.args["expr"], "0.25*waist+10")
        self.assertIn("waist_half", h.quantities)

    def test_constraint_vocabulary_is_the_ten_types(self):
        self.assertEqual(len(CONSTRAINT_TOKENS), 10)
        seen = set()
        for s in _samples():
            seen |= set(s["graph"].summary())
        self.assertEqual(seen, set(CONSTRAINT_TOKENS))

    def test_noncanonical_vertex_order_is_canonicalised(self):
        s = make_sample("bodice_half", 5)
        p, g = s["pattern"].copy(), s["graph"]
        sl = p.panels["sleeve"]
        perm = [2, 0, 4, 1, 3]                         # new index of old vertex k
        V = np.zeros_like(sl.vertices)
        for old, new in enumerate(perm):
            V[new] = sl.vertices[old]
        sl.vertices = V
        sl.endpoints = [(perm[i], perm[j]) for i, j in sl.endpoints]
        tangent_xy = s["pattern"].panels["sleeve"].vertices[3]
        g2 = ConstraintGraph.from_json(g.to_json())
        for c in g2.by_type("tangent"):
            c.args["vertex"] = perm[3]
        self.assertEqual(g2.validate_against(p), [])
        q, h, problems = text_to_pattern(pattern_to_text(p, g2))
        self.assertEqual(problems, [])
        t = h.by_type("tangent")[0]
        np.testing.assert_allclose(q.panels["sleeve"].vertices[t.args["vertex"]], tangent_xy, atol=0.5)
        for k, e in enumerate(q.panels["sleeve"].edges):
            np.testing.assert_allclose(e.start, s["pattern"].panels["sleeve"].edges[k].start, atol=0.5)


class CompactMirrorTest(unittest.TestCase):
    def test_compact_mode_reconstructs_mirrored_panels(self):
        s = make_sample("bodice_full", 7)
        p, g = s["pattern"], s["graph"]
        full, compact = pattern_to_text(p, g), pattern_to_text(p, g, compact_mirror=True)
        obj = json.loads(compact)
        self.assertEqual(sorted(x["name"] for x in obj["panels"]), ["back_r", "front_r", "sleeve_r"])
        self.assertEqual(obj["meta"]["compact_mirror"], 1)
        self.assertLess(len(compact), 0.8 * len(full))
        q, h, problems = text_to_pattern(compact)
        self.assertEqual(problems, [])
        self.assertEqual(set(q.panels), set(p.panels))
        self.assertEqual(sorted(q.meta["reconstructed_mirror"]), ["back_l", "front_l", "sleeve_l"])
        for n in ("front_l", "back_l", "sleeve_l"):
            a, b = p.panels[n], q.panels[n]
            self.assertEqual([e.kind for e in a.edges], [e.kind for e in b.edges])
            self.assertLessEqual(np.abs(a.vertices - b.vertices).max(), 0.75)
            for ea, eb in zip(a.edges, b.edges):
                for pa, pb in zip(ea.pts, eb.pts):
                    self.assertLessEqual(np.abs(pa - pb).max(), 1.0)
            self.assertGreater(b.area(), 0)
            self.assertEqual(b.meta.get("placement_source"), "mirror_heuristic")
        self.assertEqual(_stitch_set(q), _stitch_set(p))
        pr = constraint_pr(h, g)
        self.assertEqual((pr["overall"]["precision"], pr["overall"]["recall"]), (1.0, 1.0))
        for c in h.by_type("mirror"):     # exact b -> a vertex correspondence for the solver
            a, b = q.panels[c.args["panel_a"]], q.panels[c.args["panel_b"]]
            for vb, va in c.args["vertex_map"].items():
                ax = c.args["axis"]
                from sewable.gen.schema import reflect_points
                np.testing.assert_allclose(reflect_points(a.vertices[va], ax["point"], ax["dir"]),
                                           b.vertices[int(vb)], atol=1e-6)

    def test_compact_mode_remaps_rotated_panel_b(self):
        """panel_b stored with a different starting edge: references are remapped to the canonical copy."""
        s = make_sample("bodice_full", 8)
        p, g = s["pattern"].copy(), ConstraintGraph.from_json(s["graph"].to_json())
        pb = p.panels["sleeve_l"]
        n, k = pb.n_edges(), 2
        old2new = {i: (i - k) % n for i in range(n)}
        pb.edges = pb.edges[k:] + pb.edges[:k]
        pb.roles = pb.roles[k:] + pb.roles[:k]
        pb.endpoints = pb.endpoints[k:] + pb.endpoints[:k]
        for st in p.stitches:
            for side in ("a", "b"):
                ref = getattr(st, side)
                if ref[0] == "sleeve_l":
                    setattr(st, side, ("sleeve_l", old2new[ref[1]]))
        for c in g.constraints:
            for key in ("a", "b"):
                if key in c.args and c.args[key][0] == "sleeve_l":
                    c.args[key] = ("sleeve_l", old2new[c.args[key][1]])
        self.assertEqual(g.validate_against(p), [])
        text = pattern_to_text(p, g, compact_mirror=True)
        self.assertNotIn('"name":"sleeve_l"', text)
        q, h, problems = text_to_pattern(text)
        self.assertEqual(problems, [])
        # every original stitch has a decoded stitch joining geometrically identical edges
        for st in p.stitches:
            ea, eb = p.edge(st.a), p.edge(st.b)
            hit = False
            for sq in q.stitches:
                fa, fb = q.edge(sq.a), q.edge(sq.b)
                if np.abs(ea.start - fa.start).max() < 1 and np.abs(ea.end - fa.end).max() < 1 and \
                        np.abs(eb.start - fb.start).max() < 1 and np.abs(eb.end - fb.end).max() < 1:
                    hit = sq.flip == st.flip
            self.assertTrue(hit, f"stitch {st.a}-{st.b} not reconstructed")
        self.assertEqual(h.summary(), g.summary())

    def test_non_mirror_panel_is_not_dropped(self):
        s = make_sample("bodice_full", 9)
        p, g = s["pattern"].copy(), s["graph"]
        p.panels["back_l"].vertices[2] += np.array([15.0, 0.0])   # no longer a mirror image
        p.panels["back_l"].sync_edges()
        obj = json.loads(pattern_to_text(p, g, compact_mirror=True))
        self.assertIn("back_l", [x["name"] for x in obj["panels"]])
        self.assertNotIn("front_l", [x["name"] for x in obj["panels"]])


class MalformedInputTest(unittest.TestCase):
    def setUp(self):
        s = make_sample("bodice_full", 11)
        self.text = pattern_to_text(s["pattern"], s["graph"])
        self.compact = pattern_to_text(s["pattern"], s["graph"], compact_mirror=True)

    def test_never_raises(self):
        rng = random.Random(0)
        bad = ["", "   ", "no json here", "{", "[1,2,3]", '{"panels": 5}', "null", "{\"meta\":", None, 123,
               b'{"panels":[]}', self.text.replace("[", "(", 3), self.text[::-1]]
        for k in range(0, len(self.text), 37):
            bad.append(self.text[:k])
        for k in range(0, len(self.compact), 53):
            bad.append(self.compact[:k])
        for _ in range(60):
            t = list(self.text)
            for _ in range(rng.randint(1, 5)):
                i = rng.randrange(len(t))
                op = rng.random()
                if op < 0.4:
                    del t[i]
                elif op < 0.7:
                    t.insert(i, rng.choice('[]{},:"0123abc-'))
                else:
                    t[i] = rng.choice('[]{},:"x')
            bad.append("".join(t))
        for b in bad:
            out = text_to_pattern(b)
            self.assertEqual(len(out), 3)
            p, g, problems = out
            self.assertIsInstance(problems, list)
            self.assertEqual(p.meta["rejected"], is_rejected(problems))

    def test_truncation_is_repaired_not_rejected(self):
        cut = self.text[: int(0.6 * len(self.text))]
        p, g, problems = text_to_pattern(cut)
        self.assertTrue(any("repaired" in x for x in problems))
        self.assertGreater(len(p.panels), 0)
        self.assertGreater(len(p.stitches), 0)
        self.assertFalse(is_rejected(problems))
        self.assertTrue(any("truncated" in x or "no seam relation" in x or "repaired" in x for x in problems))

    def test_rejections(self):
        p, g, problems = text_to_pattern("I cannot draw this garment.")
        self.assertTrue(is_rejected(problems))
        self.assertTrue(p.meta["rejected"])
        obj = json.loads(self.text)
        obj["stitches"] = []
        p, g, problems = text_to_pattern(json.dumps(obj))
        self.assertTrue(any(x.startswith("reject: no valid stitches") for x in problems))
        obj["panels"] = []
        p, g, problems = text_to_pattern(json.dumps(obj))
        self.assertTrue(any(x.startswith("reject: no valid panels") for x in problems))

    def test_invalid_items_are_skipped_and_reported(self):
        obj = json.loads(self.text)
        obj["constraints"].append(["seam_equal", ["nope", 0], ["front_r", 0]])
        obj["constraints"].append(["gather", ["front_r", 0], ["back_r", 0], 1.02])
        obj["constraints"].append(["warp_drive", 1])
        obj["constraints"].append(["fold", "front_r", 99])
        obj["stitches"].append([["front_r", 99], ["back_r", 0], 1])
        obj["panels"][0]["edges"][0] = ["spline", [1, 2]]
        dropped = obj["constraints"].pop(0)                      # a seam relation -> its stitch loses intent
        p, g, problems = text_to_pattern(json.dumps(obj))
        self.assertFalse(is_rejected(problems))
        joined = "\n".join(problems)
        for frag in ("unknown panel 'nope'", "gather ratio", "unknown constraint type", "out of range",
                     "unknown edge type", "has no seam relation"):
            self.assertIn(frag, joined)
        self.assertIn(dropped[0], ("seam_equal", "ease", "gather"))
        self.assertTrue(any(s.type == "unknown" for s in p.stitches))   # intent missing, never inferred


class TaskFormatsTest(unittest.TestCase):
    def test_constraint_only_target_with_geometry(self):
        s = make_sample("dart_skirt", 4)
        geo = geometry_text(s["pattern"], s["graph"])
        con = constraints_text(s["pattern"], s["graph"])
        self.assertNotIn("panels", con)
        p, g, problems = text_to_pattern(con, geometry_text=geo)
        self.assertEqual(problems, [])
        self.assertEqual(g.summary(), s["graph"].summary())
        # garbage constraint text: geometry still decodes, problem reported, not rejected
        p, g, problems = text_to_pattern("oops", geometry_text=geo)
        self.assertFalse(is_rejected(problems))
        self.assertEqual(len(g.constraints), 0)
        self.assertTrue(problems)

    def test_json_schema_shape(self):
        sch = json_schema()
        self.assertEqual(sch["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(len(sch["$defs"]["constraint"]["oneOf"]), 10)
        names = {alt["prefixItems"][0]["const"] for alt in sch["$defs"]["constraint"]["oneOf"]}
        self.assertEqual(names, set(CONSTRAINT_TOKENS))
        json.dumps(sch)
        self.assertEqual(json_schema("constraints")["required"], ["constraints", "quantities"])

    def test_json_schema_validates_generated_text(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema not installed")
        for s in _samples():
            jsonschema.validate(json.loads(pattern_to_text(s["pattern"], s["graph"])), json_schema())

    def test_token_stats(self):
        texts = [pattern_to_text(s["pattern"], s["graph"]) for s in _samples()]
        st = token_stats(texts)
        self.assertEqual(st["method"], "estimate")
        self.assertGreater(st["mean"], 100)
        self.assertLess(st["max"], 6000)
        st2 = token_stats(texts, tokenizer=lambda t: t.split(","))
        self.assertEqual(st2["method"], "tokenizer")
        self.assertEqual(estimate_tokens("[12,-3]"), 6)   # [ 1 2 ,- 3 ]


if __name__ == "__main__":
    unittest.main()
