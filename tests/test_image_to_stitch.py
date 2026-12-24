import json
from pathlib import Path

import image_to_stitch as tool
import pytest

from sewable.gen.stitch_program import compact


def record(raw, ok=True):
    return {
        "seconds": 1.0,
        "raw": [raw],
        "texts": [raw if ok else ""],
        "diagnostics": [{"complete": ok}],
    }


@pytest.mark.parametrize("arm", ["program", "geometry"])
def test_one_image_export(tmp_path, arm):
    p = Path("examples/stitch_program/program.json")
    data = json.loads(p.read_text(encoding="utf8"))
    if arm == "geometry":
        del data["relations"]
    raw = compact(data)
    out = tmp_path / "one"
    result = tool.export(out, arm, record(raw), {})
    assert result["status"] == "ok"
    assert (out / "raw.txt").read_text(encoding="utf8") == raw
    assert json.loads((out / "decoded.json").read_text()) == data
    assert (out / "raw.pattern.json").exists()
    assert (out / "predicted.pattern.json").exists() == (arm == "program")
    assert all(v["max_l1_mm"] <= 10.00001 for v in result["requests"].values())
    assert (out / "equal.constraints.json").exists()
    with pytest.raises(FileExistsError):
        tool.export(out, arm, record(raw), {})


def test_failed_prefix(tmp_path):
    info = tool.export(tmp_path / "one", "program", record("{", False), {})
    assert info["status"] == "incomplete"
    assert sorted(f.name for f in (tmp_path / "one").iterdir()) == [
        "raw.txt",
        "report.json",
    ]
    assert (
        tool.export(tmp_path / "bad", "program", record("{}"), {})["status"]
        == "rejected"
    )


def test_no_metadata_in_prompt():
    image = "example.png"
    case = {"rank": 1, "images": [image], "design_id": None, "garment_id": None}
    assert tool.model_input(case) == tool.model_input(
        {**case, "rank": 55, "design_id": "hidden", "garment_id": "hidden"}
    )
    with pytest.raises(ValueError):
        tool.model_input({**case, "pattern": "hidden"})
