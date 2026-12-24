"""Optional CPU path test with the real processor and a fixed token stream."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import image_to_stitch as tool
import pytest

from sewable.gen.stitch_program import compact


@pytest.mark.parametrize("arm", ["geometry", "program"])
def test_local_processor_and_guard(arm, monkeypatch):
    base = os.environ.get("STITCH_BASE")
    adapter = os.environ.get("STITCH_" + arm.upper())
    if not base or not adapter:
        pytest.skip(
            "Set STITCH_BASE and STITCH_" + arm.upper() + " for the local CPU check"
        )
    import torch
    from PIL import Image

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    obj = json.loads(
        Path("examples/stitch_program/program.json").read_text(encoding="utf8")
    )
    for panel in obj["panels"]:
        panel["place"] = [0, 0, 0, 0, 0, 0]
    if arm == "geometry":
        del obj["relations"]
    expected = compact(obj)

    with TemporaryDirectory() as folder:
        root = Path(folder)
        img = root / "input.png"
        Image.new("RGB", (256, 320), "gray").save(img)
        _, processor, case, proof = tool.inputs(img, Path(base), Path(adapter), arm)
        tokens = processor.tokenizer
        ids = tokens.encode(expected, add_special_tokens=False)

        class Forced:
            device = "cpu"

            def eval(self):
                return self

            def generate(
                self, input_ids, pixel_values, image_grid_thw, logits_processor, **kw
            ):
                assert len(image_grid_thw) == 1 and pixel_values.numel() > 0
                assert input_ids.shape == (1, proof["input_tokens"])
                assert kw["max_new_tokens"] == 8192 and not kw["do_sample"]
                scores = torch.zeros((1, len(tokens)))
                for index in [*ids, tokens.eos_token_id]:
                    scores.zero_()
                    scores[0, index] = 1
                    chosen = logits_processor(input_ids, scores).argmax(
                        -1, keepdim=True
                    )
                    assert chosen.item() == index
                    input_ids = torch.cat((input_ids, chosen), dim=1)
                return input_ids

        rec = tool.decoder.decode_group(Forced(), processor, [case], arm)
        tool.decoder.checked_batch([case], arm, rec)
        assert rec["texts"] == [expected]
        info = tool.export(root / "out", arm, rec, proof)
        assert info["status"] == "ok"
        assert info["requests"]["equal"]["within_3mm"]
        assert ("predicted" in info["requests"]) == (arm == "program")
