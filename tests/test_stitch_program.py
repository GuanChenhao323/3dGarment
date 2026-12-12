import json
import unittest

from sewable.gen.stitch_program import compact, decode, expand, pack, prompt, targets


def panels():
    return {
        "meta": {"units": "mm", "n_panels": 2, "n_stitches": 3, "compact_mirror": 0},
        "panels": [
            {
                "name": name,
                "verts": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "edges": [["line"]] * 4,
            }
            for name in ("a", "b")
        ],
        "stitches": [[["a", i], ["b", i], 1] for i in range(3)],
    }


def record():
    g = panels()
    for s in g["stitches"]:
        s.extend([100, 100])
    labels = {
        "constraints": [
            ["gather", ["b", 2], ["a", 2], 1.25],
            ["ease", ["a", 1], ["b", 1], 0.05],
            ["seam_equal", ["b", 0], ["a", 0]],
        ]
    }
    return {
        "geometry_text": compact(g),
        "messages": [{"content": [{"text": compact(labels)}]}],
        "split": "train",
        "task": "geo2con",
        "target_format": "constraints",
        "compact_mirror": False,
        "meta": {"vocab": "sgsl-2", "perturb_geometry": None},
    }


class StitchProgram(unittest.TestCase):
    def test_common_prefix_and_independent_decode(self):
        pair = targets(record())
        self.assertEqual(pair["geometry"], compact(panels()))
        self.assertTrue(pair["program"].startswith(pair["geometry"][:-1]))
        self.assertEqual(*[prompt("image", t)[:2] for t in pair.values()])
        for arm, text in pair.items():
            geom, ops = decode(text, arm)
            self.assertEqual(geom, pair["geometry"])
            rel = json.loads(ops)["constraints"]
            if arm == "program":
                self.assertEqual(rel[2], ["gather", ["b", 2], ["a", 2], 1.25])
                self.assertEqual(rel[1], ["ease", ["a", 1], ["b", 1], 0.05])
            else:
                self.assertFalse(rel)

    def test_fail_closed(self):
        for codes in (
            [0, 0],
            [0, 0, 0, 0],
            [0, 0, ["gather", 0, 1.09]],
            [0, 0, ["ease", 2, 0.1]],
            [False, 0, 0],
        ):
            with self.assertRaises(ValueError):
                expand(panels(), codes)
        for arm in ("program", "geometry"):
            with self.assertRaises(ValueError):
                decode(
                    targets(record())["geometry" if arm == "program" else "program"],
                    arm,
                )
        g = panels()
        with self.assertRaises(ValueError):
            pack(g, [])
        g["stitches"][2][0] = ["a", 0]
        with self.assertRaises(ValueError):
            expand(g, [0, 0, 0])

    def test_no_test_labels_or_lengths(self):
        with self.assertRaises(ValueError):
            targets({**record(), "split": "test"})
        with self.assertRaises(ValueError):
            decode(record()["geometry_text"], "geometry")

    def test_unstitched_relations_never_supply_training_or_grading_labels(self):
        from collections import Counter

        from sewable.eval.sewability import intent_transfer
        from sewable.gen.schema import text_to_pattern

        g = panels()
        ops = expand(g, [0, 0, ["gather", 1, 1.25]])
        raw = text_to_pattern(compact(g))[0]
        g["stitches"].pop()
        g["meta"]["n_stitches"] = 2
        excluded = Counter()
        self.assertEqual(pack(g, ops, excluded=excluded), [0, 0])
        self.assertEqual(excluded, {"gather": 1})
        gt, truth, _ = text_to_pattern(
            compact({**g, "constraints": ops}), provenance="harvested"
        )
        self.assertEqual(len(truth.constraints), 3)
        _, info = intent_transfer(raw, gt, truth)
        self.assertEqual(info["n_gt_match"], 2)
        self.assertEqual(info["n_unmatched"], 1)
