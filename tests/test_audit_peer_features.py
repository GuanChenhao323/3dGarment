import pytest
from audit_peer_features import MODES, scopes, summarize


def test_fixed_threshold():
    def tag(x, y):
        return scopes(
            {"modal": False, "scores": {"before_equal_hull": x, "before_all_hull": y}}
        )

    assert tag(3, 0) == ["other", "inside"]
    assert tag(-4, -3.1) == ["other", "outside", "global_out"]
    with pytest.raises(ValueError):
        tag(1, 4)


def test_paired_by_design():
    e = {k: 2 for k in MODES}
    rows = [
        {
            "rank": 1,
            "items": [
                {
                    "scopes": ["other"],
                    "error": {**e, "scalar": 4, **{k + "_shift": -5 for k in e}},
                    "final": {**{k: 1 for k in e}, "scalar": 0},
                }
            ],
        }
    ]
    table = summarize(rows)["pairs.csv"]
    row = next(r for r in table if r["metric"] == "pass" and r["control"] == "scalar")
    assert row["delta"] == row["lo"] == row["hi"] == 1000000
    assert row["higher"] == 1
