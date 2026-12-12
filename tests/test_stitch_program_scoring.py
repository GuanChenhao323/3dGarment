import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sewable.gen.stitch_program import ARMS, compact, targets
from tests.test_stitch_program import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import predict_stitch_program as inference
import score_stitch_program as score


class IndependentScores(unittest.TestCase):
    def setUp(self):
        self.r = record()
        self.gt = score.reference(self.r)
        self.texts = targets(self.r)

    def test_claiming_plain_on_required_gather_fails(self):
        doc = json.loads(self.texts["program"])
        doc["relations"] = [0, 0, 0]
        rows, trace = score.assess(1, "program", compact(doc), *self.gt)
        raw, equal, pred, oracle = rows
        self.assertEqual(
            [raw["t2"], equal["t2"], pred["t2"], oracle["t2"]], [0, 0, 0, 1]
        )
        self.assertEqual(oracle["gather_repair"], 1)
        self.assertLessEqual(oracle["max_l1_mm"], 10.00001)
        self.assertTrue(all(r["source"] == "gt_match" for r in trace["reference_map"]))

    def test_cannot_claim_gather_to_cover_plain_mismatch(self):
        r = record()
        labels = json.loads(r["messages"][-1]["content"][0]["text"])
        labels["constraints"][0] = ["seam_equal", ["b", 2], ["a", 2]]
        r["messages"][-1]["content"][0]["text"] = compact(labels)
        rows, _ = score.assess(1, "program", self.texts["program"], *score.reference(r))
        self.assertEqual([r["t2"] for r in rows], [1, 1, 0, 1])
        self.assertEqual(rows[2]["harm"], 1)

    def test_failure_denominator(self):
        rows = []
        for rank in (1, 2, 3):
            for arm in ARMS:
                text = (
                    self.texts[arm]
                    if rank == 1
                    else self.texts["geometry"] if rank == 2 else ""
                )
                group, _ = score.assess(rank, arm, text, *self.gt)
                rows.extend(group)
        summary = score.summarize(rows, 3)
        self.assertEqual(
            summary["program_predicted"]["status"],
            {"ok": 1, "relation_rejected": 1, "generation_rejected": 1},
        )
        self.assertEqual(summary["primary"]["n"], 3)
        self.assertEqual(summary["primary"]["n10"], 1)
        self.assertEqual(summary["program_predicted"]["cd_n"], 1)
        self.assertAlmostEqual(summary["program_predicted"]["f1"], 1 / 3)
        with self.assertRaises(ValueError):
            score.summarize(rows[:-1], 3)

    def test_solver_exception_keeps_design(self):
        with patch.object(score, "solve_local", side_effect=ArithmeticError("example")):
            rows, _ = score.assess(1, "program", self.texts["program"], *self.gt)
        self.assertEqual(rows[2]["status"], "solver_failed")
        self.assertEqual(rows[2]["t2"], 0)
        self.assertEqual(rows[0]["status"], "ok")

    def test_one_batch_per_arm_and_blind_prompts(self):
        with TemporaryDirectory() as t:
            d = Path(t)
            case = {"rank": 1, "images": ["dummy"], "garment_id": "g", "design_id": "d"}
            self.assertEqual(set(inference.model_input(case)), {"images", "messages"})
            with self.assertRaises(ValueError):
                inference.model_input({**case, "geometry_text": "leak"})
            from score_stitch_support import run as stratify

            train = d / "geometry.train.jsonl"
            train.write_text(
                compact(
                    {
                        "task": "img2pat",
                        "design_id": "other",
                        "split": "train",
                        "messages": [
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "text", "text": self.texts["geometry"]}
                                ],
                            }
                        ],
                    }
                )
                + "\n"
            )
            inference.record_json(
                d / "paired.json",
                {
                    "sizes": {"train": 1},
                    "smoke": True,
                    "train": {"geometry": {"sha256": inference.digest(train)}},
                },
            )
            manifest = {
                "cases": [case],
                "split": "val",
                "paired": inference.digest(d / "paired.json"),
            }
            inference.record_json(d / "inputs.json", manifest)
            ref = {**self.r, **case, "split": "val"}
            (d / "ref.jsonl").write_text(compact(ref) + "\n")
            for arm in ARMS:
                folder = d / arm
                folder.mkdir()
                inference.record_json(
                    folder / "protocol.json",
                    {
                        "batch": 1,
                        "inputs": inference.digest(d / "inputs.json"),
                        "weights": arm,
                        "arm": arm,
                    },
                )
                with self.assertRaises(FileNotFoundError):
                    inference.collect(d, arm, manifest)
                inference.record_json(
                    folder / "batch_0001.json",
                    {
                        "ranks": [1],
                        "texts": [self.texts[arm]],
                        "prompts": inference.identity([case]),
                    },
                )
            score.run(d, d / "ref.jsonl", d / "results")
            result = inference.read(d / "results/summary.json")
            self.assertEqual(result["primary"]["n10"], 1)
            self.assertEqual(result["primary"]["n"], 1)
            self.assertEqual(result["geometry_raw"]["t2"], 0)
            self.assertEqual(result["program_predicted"]["t2"], 1)
            stratify(d, d, d / "results", d / "ref.jsonl", d / "strata")
            by_support = inference.read(d / "strata/support.json")
            self.assertEqual(by_support["seen"]["program_predicted"]["joint"], 1)
            self.assertEqual(by_support["seen"]["geometry_raw"]["joint"], 0)
            self.assertEqual(by_support["unseen"]["program_predicted"]["n"], 0)

    def test_ratio_intervention_preserves_wrong_type_and_side(self):
        from diagnose_generated_gather_ratios import replace

        a, b, c, d, e, f = [[p, 0] for p in "abcdef"]
        original = [["gather", a, b, 1.2], ["gather", c, d, 1.3], ["seam_equal", e, f]]
        ref = [["gather", a, b, 1.5], ["gather", d, c, 1.6], ["gather", e, f, 1.7]]
        ops, eligible, changed = replace(original, ref)
        self.assertEqual(original[0][-1], 1.2)
        self.assertEqual(ops[0][-1], 1.5)
        self.assertEqual(ops[1:], original[1:])
        self.assertEqual(eligible, changed)
        self.assertEqual(len(changed), 1)
