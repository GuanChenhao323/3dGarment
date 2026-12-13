import pytest
from decode_paired_development import BATCH, CAP, SIZE, checked_batch, subset
from predict_stitch_program import (
    batches,
    digest,
    identity,
    model_input,
    read,
    record_json,
)
from stitch_prefix import Prefix

from sewable.gen.stitch_program import ARMS, compact
from tests.test_stitch_prefix import sample


def cases(n):
    return [
        {"rank": i, "images": [f"{i}.png"], "design_id": i, "garment_id": i}
        for i in range(1, n + 1)
    ]


def generate(group, arm):
    obj = sample()
    if arm == "geometry":
        obj.pop("relations")
    text = compact(obj)
    raw = [text, text[:20], text[:-1]] + [text] * (len(group) - 3)
    diagnostics = []
    for i, r in enumerate(raw):
        node = Prefix(arm)
        assert node.feed(r)
        diagnostics.append(
            {
                "complete": node.done,
                "phase": node.phase,
                "dead_end": i == 1,
                "tokens": CAP if i == 2 else 40,
            }
        )
    return {
        "prompts": identity(group),
        "ranks": [x["rank"] for x in group],
        "raw": raw,
        "diagnostics": diagnostics,
        "texts": [
            x if d["complete"] else "" for x, d in zip(raw, diagnostics, strict=True)
        ],
    }


@pytest.mark.parametrize("arm", ARMS)
def test_truncation_dead_end_and_tail(arm):
    groups = list(batches(cases(SIZE), BATCH))
    assert len(groups) == 63 and len(groups[-1]) == 4
    for g in (groups[0], groups[-1]):
        data = generate(g, arm)
        checked_batch(g, arm, data)
        with pytest.raises(ValueError):
            checked_batch(g[::-1], arm, data)
        data["texts"][1] = data["raw"][1]
        with pytest.raises(ValueError):
            checked_batch(g, arm, data)
        data["texts"][1] = ""
        data["diagnostics"][2]["tokens"] -= 1
        with pytest.raises(ValueError):
            checked_batch(g, arm, data)
        with pytest.raises(ValueError):
            model_input({**g[0], "relations": [0]})


def test_first_is_byte_identical(tmp_path):
    data = {"cases": cases(SIZE), "split": "val"}
    record_json(tmp_path / "inputs.json", data)
    for arm in ARMS:
        out = tmp_path / arm
        out.mkdir()
        record_json(
            out / "protocol.json",
            {"inputs": digest(tmp_path / "inputs.json"), "n": SIZE},
        )
        record_json(out / "batch_0001.json", generate(data["cases"][:BATCH], arm))
    first = subset(tmp_path, data)
    assert len(read(first / "inputs.json")["cases"]) == BATCH
    assert subset(tmp_path, data) == first
    for arm in ARMS:
        assert digest(first / arm / "batch_0001.json") == digest(
            tmp_path / arm / "batch_0001.json"
        )
    (tmp_path / "program/batch_0001.json").write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        subset(tmp_path, data)
