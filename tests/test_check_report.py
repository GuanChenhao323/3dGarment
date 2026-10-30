import json
import unittest

from sewable.check import CheckConfig, Item, Report


class ReportFormatTest(unittest.TestCase):
    def test_item_keys_match_conventions(self):
        it = Item("T2", "seam_length", "fail", {"stitch": 7, "panels": ["front", "sleeve_r"], "edges": [3, 0]},
                  4.6, 3.0, "mm", "msg")
        self.assertEqual(set(it.to_dict()), {"level", "check", "status", "ids", "value", "threshold", "unit", "message"})
        self.assertEqual(Item.from_dict(it.to_dict()), it)

    def test_invalid_status_and_level(self):
        with self.assertRaises(ValueError):
            Item("T2", "x", "ok")
        with self.assertRaises(ValueError):
            Item("T9", "x", "pass")

    def test_spr_requires_evaluated_t1_t2(self):
        r = Report("p")
        r.add("T1", "blocked", "skip")
        r.add("T2", "blocked", "skip")
        self.assertFalse(r.spr())
        r = Report("p")
        r.add("T1", "panel_geometry", "pass")
        r.add("T2", "seam_length", "warn", value=2.0)
        r.add("T3", "cut_line", "fail")
        self.assertTrue(r.spr())          # T3 failures do not affect SPR
        self.assertFalse(r.passed("T3"))
        r.add("T2", "seam_length", "fail", value=5.0)
        self.assertFalse(r.spr())

    def test_summary_and_json(self):
        r = Report("p")
        r.add("T1", "panel_geometry", "pass")
        r.add("T2", "seam_length", "fail", {"stitch": 0}, float("nan"), 3.0, "mm")
        s = r.summary()
        self.assertEqual(s["T2"]["status"], "fail")
        self.assertEqual(s["T2"]["fail_checks"], ["seam_length"])
        self.assertEqual(s["T5"]["status"], "skip")
        j = json.loads(json.dumps(r.to_json()))     # strictly serialisable (NaN -> null)
        self.assertIsNone(j["items"][1]["value"])
        r2 = Report.from_json(j)
        self.assertEqual(len(r2.items), 2)
        self.assertIn("SPR=FAIL", str(r))

    def test_config_roundtrip_and_yaml(self):
        cfg = CheckConfig()
        self.assertEqual(CheckConfig.from_dict(cfg.to_dict()), cfg)
        y = CheckConfig.from_yaml("configs/check_default.yaml")
        self.assertEqual(y.plain_warn_mm, 3.0)
        with self.assertRaises(ValueError):
            CheckConfig.from_dict({"nonsense": 1})


if __name__ == "__main__":
    unittest.main()
