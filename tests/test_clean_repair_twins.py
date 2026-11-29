import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_clean_repair_twins import score


def test_clean_twin_motion_disqualifies_apparent_repair(tmp_path):
    clean, damaged = tmp_path / "clean", tmp_path / "damaged"
    for folder in (clean, damaged):
        folder.mkdir()
        is_clean = folder == clean
        protocol = {
            "clean": "a",
            "damage": "a" if is_clean else "b",
            "weights": "w",
            "ids": ["case"],
            "source": {"method": "s"},
        }
        (folder / "protocol.json").write_text(json.dumps(protocol))
        (folder / "summary.json").write_text('{"n":1}')
        broken = {"seam_equal": 0, "gather": int(not is_clean)}
        arm = {"lost": 0, "untouched_over_1mm": 0, "recovered": broken}
        row = {
            "id": "case",
            "design": "design",
            "broken": broken,
            "points": 3,
            "unchanged_points": 3 if is_clean else 1,
            "arms": {"a": arm, "b": {**arm, "untouched_over_1mm": int(is_clean)}},
        }
        (folder / "row.json").write_text(json.dumps(row))
    result = score(clean, damaged, "a", ["b"])
    ceiling = result["oracle_any_one_candidate"]
    assert ceiling["targets"]["gather"] == ceiling["safe_on_damaged"]["gather"] == 1
    assert ceiling["safe_on_both"]["gather"] == 0
    z = result["summary"]
    assert z["gather"]["arms"]["a"]["pass"] == 1
    assert z["gather"]["arms"]["b"]["losses"] == 1
    assert z["both"]["eligible"] == 0
    protocol["source"]["method"] = "changed"
    (damaged / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="methods differ"):
        score(clean, damaged, "a")
