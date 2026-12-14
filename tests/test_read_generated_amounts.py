import sys
from pathlib import Path

import pytest

from sewable.gen.stitch_program import targets
from tests.test_stitch_program import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from read_closed_amounts import readback
from read_generated_amounts import check_replay
from read_paired_amounts import grade, infer, reference
from score_stitch_program import assess


@pytest.mark.parametrize("key", ["program", "geometry", "rejected"])
def test_replay(key):
    gt = reference(record())
    text = targets(record()).get(key, "")
    raw, _, row, _ = assess(1, "program", text, *gt)[0]
    rows, _ = grade(text, "program", gt)
    check_replay(rows["measured"], raw, False)
    check_replay(rows["original"], row, True)
    with pytest.raises(ValueError):
        check_replay(rows["original"], {**row, "f1": row["f1"] + 0.1}, True)


def test_readback_distinguishes_prediction_from_reference():
    p, decisions = infer(targets(record())["program"], "program")
    ops = decisions["original"]
    scores = readback(p, ops, decisions)
    assert scores["learned_gathers"] == 1 and scores["typed_hit"] == 0
    matched = {k: [list(x) for x in ops] for k in ("measured", "typed")}
    assert readback(p, ops, matched)["read_hit"] == 1
    matched["measured"][2][1:3] = reversed(matched["measured"][2][1:3])
    result = readback(p, ops, matched)
    assert result["read_hit"] == result["same_donor"] == 0 and result["typed_hit"] == 1
    with pytest.raises(ValueError):
        readback(p, ops[::-1], matched)


def test_constant_keeps_predictions_and_direction():
    from probe_free_constant import constant

    codes = [0, ["gather", 1, 1.52], ["gather", 0, 1.1]]
    fixed = constant(codes)
    assert fixed == [0, ["gather", 1, 1.1], ["gather", 0, 1.1]]
    assert codes[1][2] == 1.52
    assert constant(fixed) == fixed
    with pytest.raises(ValueError):
        constant([["ease", 1, 0.02]])


def test_counterfactual_preserves_ease_and_geometry():
    import json

    from check_paired_constant import probe, substitute

    ref = record()
    text = targets(ref)["program"]
    updated, n = substitute(text)
    assert n == 1
    obj = json.loads(text)
    obj["relations"][2][2] = 1.1
    assert json.loads(updated) == obj
    rows, proof = grade(text, "program", reference(ref))
    old = {"rows": {"program": rows}, "proof": {"program": proof}}
    result = probe(text, ref, old)
    assert result["original"]["gather"] == 1
    assert result["constant"]["gather"] == 0
    assert result["original"]["ease"] == result["constant"]["ease"] == 1
    empty = {"rows": {"program": {"original": {"generation_rejected": 1}}}}
    assert probe("", ref, empty)["constant"]["generation_rejected"] == 1
