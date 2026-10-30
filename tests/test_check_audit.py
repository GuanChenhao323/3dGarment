import inspect
import os
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sewable.check import audit
from sewable.check.audit import compare_roundtrip, reparse_dxf
from sewable.compile import CompileProfile, compile_pattern, read_dxf, write_dxf

from tests.fixtures_check_compile import clean_bodice, clean_skirt, full_graph


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, p, g, profile=None, name="a.dxf"):
        cp = compile_pattern(p, g, profile)
        path = os.path.join(self.tmp.name, name)
        write_dxf(cp, path)
        return cp, path

    def test_parser_is_independent(self):
        src = inspect.getsource(audit)
        self.assertNotIn("from ..compile", src)
        self.assertNotIn("import sewable.compile", src)
        self.assertNotIn("read_dxf", re.sub(r'""".*?"""', "", src, flags=re.S))

    def test_reparse_matches_pattern_within_half_mm(self):
        for p in (clean_bodice(), clean_skirt()):
            g = full_graph(p)
            cp, path = self._write(p, g)
            rp = reparse_dxf(path)
            items = compare_roundtrip(p, cp, rp, 0.5)
            self.assertTrue(items)
            for it in items:
                self.assertEqual(it.status, "pass", f"{p.name}: {it}")
            sew = [i for i in items if i.check == "audit_sewline"]
            self.assertEqual(len(sew), len(p.panels))
            self.assertTrue(all(i.value <= 0.5 for i in sew))
            self.assertEqual(rp["units"], "METRIC")
            self.assertLessEqual(rp["max_decimals"], 2)

    def test_both_parsers_agree(self):
        p = clean_bodice()
        cp, path = self._write(p, full_graph(p))
        a, b = read_dxf(path), reparse_dxf(path)
        self.assertEqual(set(a["blocks"]), set(b["pieces"]))
        for name in a["blocks"]:
            sa = [q["pts"] for q in a["blocks"][name]["polylines"] if q["layer"] == "14"][0]
            np.testing.assert_allclose(sa, b["pieces"][name]["sew"][0])
            self.assertEqual(len([q for q in a["blocks"][name]["points"] if q["layer"] == "4"]),
                             len(b["pieces"][name]["notches"]))
            self.assertEqual(a["piece_text"][name], b["pieces"][name]["text"])

    def test_english_units_are_scaled_back(self):
        p = clean_bodice()
        cp, path = self._write(p, full_graph(p), CompileProfile(units="ENGLISH"), "e.dxf")
        rp = reparse_dxf(path)
        self.assertEqual(rp["units"], "ENGLISH")
        for it in compare_roundtrip(p, cp, rp, 0.5):
            self.assertEqual(it.status, "pass", str(it))

    def test_tampered_sewline_is_caught(self):
        p = clean_bodice()
        cp, path = self._write(p, full_graph(p))
        txt = Path(path).read_text().split("\n")
        # shift every layer-14 vertex x by +1 mm
        out, in14 = [], False
        for i in range(0, len(txt) - 1, 2):
            code, val = txt[i], txt[i + 1]
            if code.strip() == "0":
                in14 = False
            if code.strip() == "8" and val.strip() == "14":
                in14 = True
            if in14 and code.strip() == "10":
                val = f"{float(val) + 1.0:.2f}"
            out += [code, val]
        bad = os.path.join(self.tmp.name, "bad.dxf")
        Path(bad).write_text("\n".join(out) + "\n")
        items = compare_roundtrip(p, cp, reparse_dxf(bad), 0.5)
        self.assertTrue(any(i.check == "audit_sewline" and i.status == "fail" for i in items))

    def test_piece_count_mismatch(self):
        p = clean_bodice()
        cp, path = self._write(p, full_graph(p))
        rp = reparse_dxf(path)
        rp["pieces"].pop(cp.pieces["sleeve"].name)
        items = compare_roundtrip(p, cp, rp)
        self.assertEqual([i.status for i in items if i.check == "audit_piece_count"], ["fail"])
        self.assertTrue(any(i.check == "audit_block" and i.status == "fail" for i in items))


if __name__ == "__main__":
    unittest.main()
