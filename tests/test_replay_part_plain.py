import pytest
from replay_part_plain import changed, policies, recompute, validate


def test_role_substitution():
    a, b, c, d = [["p", i] for i in range(4)]
    src = [["gather", a, b, 1.1], ["gather", c, d, 1.4]]
    ref = [["gather", a, b, 1.6], ["gather", d, c, 1.4]]
    assert changed(policies(src, ref)) == {
        "independent": 0,
        "amount": 1,
        "gather": 2,
        "declared": 2,
    }
    assert changed(policies(src, ref[:1]))["declared"] == 1
    with pytest.raises(ValueError):
        changed(policies(src, ref + [ref[0]]))


def test_rejected_input_must_match():
    g = {
        "scores": {
            "sum": {"raw": {"valid": 0}, "independent": {"generation_rejected": 1}}
        },
        "exact": {"sum": 0},
    }
    row = recompute(None, {"drawing": {"status": "limit"}}, g)
    assert row["scores"]["declared"] == {"generation_rejected": 1}
    row["raw"] = {"valid": 1}
    with pytest.raises(ValueError, match="Different original"):
        validate(row, g, None)
