import pytest
from grade_gather_contrast import MODES, OLD, case


def test_rejection_is_shared():
    base = {"independent": {"drawing": {"status": "limit"}}}
    old = {
        "checks": {
            "independent": {
                "raw": {"valid": 0},
                **{m: {"generation_rejected": 1} for m in OLD},
            }
        }
    }
    src = {
        "solutions": {m: {"status": "generation_rejected"} for m in MODES},
        "rules": {},
    }
    row = case(None, base, old, src)
    assert all(row["stats"][k]["generation_rejected"] for k in MODES)
    src["solutions"]["within"] = {"status": "ok"}
    with pytest.raises(ValueError):
        case(None, base, old, src)
