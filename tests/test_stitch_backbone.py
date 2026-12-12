import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_stitch_8b as study


def test_equal_budget():
    left, right = [
        study.recipe(Path("local-model"), Path("trial"), a, False) for a in study.ARMS
    ]
    for x in (left, right):
        assert x["model"]["freeze_vision"]
        assert x["lora"]["r"] == 64 and x["lora"]["alpha"] == 128
        assert study.training_plan(x, 10000, 1)["steps"] == 314
        for split in ("train", "val"):
            x["data"].pop(split)
        x["train"].pop("output_dir")
    assert left == right


def test_require_weights_and_complete_shard_list(tmp_path, monkeypatch):
    name = "a.safetensors"
    f = tmp_path / "model.safetensors.index.json"
    f.write_text(json.dumps({"weight_map": {"tensor": name}}))
    lock = tmp_path / "pin.json"
    monkeypatch.setattr(study, "MODEL", lock)
    files = {f.name: study.digest(f), name: hashlib.sha256(b"valid").hexdigest()}
    lock.write_text(json.dumps({"files": files}))
    study.verify(tmp_path, False)
    with pytest.raises(FileNotFoundError):
        study.verify(tmp_path, True)
    (tmp_path / name).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        study.verify(tmp_path, True)
    (tmp_path / name).write_bytes(b"valid")
    study.verify(tmp_path, True)
    del files[name]
    lock.write_text(json.dumps({"files": files}))
    with pytest.raises(ValueError, match="shard set"):
        study.verify(tmp_path, True)
