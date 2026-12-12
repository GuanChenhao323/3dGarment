import pytest
from direct_gather_mode import FIELDS, summarize
from transfer_gather_mode import POLICIES, replay


def test_failed_prediction_does_not_count_as_ordinary():
    failed = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
    base = {
        "checks": {
            "direct": {
                "raw": {"valid": 0},
                **dict.fromkeys(("equal", "measured", "program"), failed),
            }
        }
    }
    d = {"drawing": {"status": "limit"}}
    r = replay(d, {}, base, None)
    assert all(r[k]["generation_rejected"] for k in POLICIES)
    table = summarize([{"rank": 1, "unseen": 1, **r}])
    assert all(row["n"] == 1 for row in table["summary.csv"])
    assert all(row["n"] == 0 for row in table["changes.csv"])
    with pytest.raises(ValueError):
        replay(d, {"program": {}}, base, None)
