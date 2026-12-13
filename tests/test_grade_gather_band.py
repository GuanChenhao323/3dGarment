import pytest
from grade_gather_band import POLICIES, case


def test_ineligible_reuse():
    t = {
        "drawing": {"status": "limit"},
        "solutions": {"independent": {"status": "generation_rejected"}},
    }
    old = {
        "checks": {"transfer": {"independent": {"valid": 0}}},
        "other": {"transfer": 0},
    }
    src = {
        "eligible": 0,
        "fallback": {},
        "solutions": {m: t["solutions"]["independent"] for m in POLICIES},
    }
    assert case(None, None, t, old, src)["stats"]["margin"]["valid"] == 0
    src["solutions"]["margin"] = {"status": "ok"}
    with pytest.raises(ValueError):
        case(None, None, t, old, src)
