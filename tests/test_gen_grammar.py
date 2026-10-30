import json
import unittest

from sewable.gen.grammar_check import GrammarError, check, conforms, parse_ebnf
from sewable.gen.schema import CONSTRAINT_TOKENS, constraints_text, grammar_ebnf, pattern_to_text
from sewable.gen.synth_data import FAMILIES, make_sample


class GrammarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = [make_sample(f, s, s) for f in FAMILIES for s in (0, 1)]

    def test_grammar_parses_and_names_ten_types(self):
        for target in ("full", "constraints"):
            rules = parse_ebnf(grammar_ebnf(target))
            self.assertIn("root", rules)
        g = grammar_ebnf()
        for t in CONSTRAINT_TOKENS:
            self.assertIn(f'"[\\"{t}\\","', g)
        self.assertEqual(len(parse_ebnf(g)["con"][1]), 10)

    def test_generated_texts_conform(self):
        for s in self.samples:
            for compact in (False, True):
                t = pattern_to_text(s["pattern"], s["graph"], compact_mirror=compact)
                ok, msg = check(t)
                self.assertTrue(ok, msg)
            ok, msg = check(constraints_text(s["pattern"], s["graph"]), target="constraints")
            self.assertTrue(ok, msg)

    def test_corrupted_texts_are_rejected(self):
        t = pattern_to_text(self.samples[0]["pattern"], self.samples[0]["graph"])
        obj = json.loads(t)
        corrupt = [
            t[:-1],                                            # truncated
            t[: len(t) // 2],
            t.replace("],[", "], [", 1),                       # whitespace is not part of the canonical form
            t.replace('"seam_equal"', '"seam_eq"', 1),          # unknown constraint type
            t.replace('"line"', '"spline"', 1),                # unknown edge type
            t.replace('"verts":[[0,0]', '"verts":[[0.5,0]', 1),  # coordinates are integers (mm)
            t.replace('"units":"mm"', '"units":"cm"', 1),
            t + "x",
            "",
            json.dumps(obj),                                   # json.dumps adds spaces
        ]
        obj2 = json.loads(t)
        obj2["extra"] = 1
        corrupt.append(json.dumps(obj2, separators=(",", ":")))
        for c in corrupt:
            ok, msg = check(c)
            self.assertFalse(ok, c[:80])
            self.assertIn("grammar violation", msg) if c else None
        self.assertFalse(conforms(t, target="constraints"))

    def test_bad_grammar_raises(self):
        with self.assertRaises(GrammarError):
            parse_ebnf('root ::= missing_rule')
        with self.assertRaises(GrammarError):
            parse_ebnf('foo ::= "a"')


if __name__ == "__main__":
    unittest.main()
