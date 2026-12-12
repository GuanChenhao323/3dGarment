import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from sewable.gen.stitch_program import compact, targets
from tests.test_stitch_program import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_program_targets import audit


def test_clean_target_uses_supervised_stitches_and_counts_exclusions():
    r = record()
    obj = json.loads(r["messages"][0]["content"][0]["text"])
    obj["constraints"].append(["seam_equal", ["a", 3], ["b", 3]])
    r["messages"][0]["content"][0]["text"] = compact(obj)
    text = targets(r, excluded=Counter())["program"]
    row, details = audit(1, text, r)
    assert row["unstitched_seam_equal"] == 1
    assert row["matched"] == len(details) == 3
    assert row["over"] == row["stored"] == row["gather_ratio"] == 1
    assert row["failed"] == row["blocked"] == row["post_gather_ratio"] == 0
    with pytest.raises(ValueError, match="exact supervised"):
        audit(1, "{}", r)


def test_rounding_is_separate_from_stored_length_violation():
    r = record()
    obj = json.loads(r["geometry_text"])
    obj["stitches"][2][4] = 125
    r["geometry_text"] = compact(obj)
    row, _ = audit(2, targets(r)["program"], r)
    assert row["stored"] == 0
    assert row["introduced"] == row["over"] == 1
