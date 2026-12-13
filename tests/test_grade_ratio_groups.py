import pytest
from grade_ratio_groups import audit


def test_different_order_and_unmatched():
    g = {"slots": [6, 8, 2, 3], "groups": {"m": [[1, 2, 3], [0]]}}
    errors = [{"index": i, "role": i != 8} for i in (3, 6, 8, 2)]
    ops = [["gather", None, None, r] for r in (1.2, 1.2, 1.3, 1.2)]
    assert audit(g, errors, ops)["m"] == {
        "slots": 4,
        "confirmed": 3,
        "proposed": 3,
        "known": 1,
        "equal": 1,
        "different": 0,
        "unknown": 2,
        "target": 3,
    }
    ops[-1][-1] = 1.3
    assert audit(g, errors, ops)["m"]["different"] == 1
    g["groups"]["m"] = [[1, 2], [1, 0]]
    with pytest.raises(ValueError):
        audit(g, errors, ops)


def test_empty_graph():
    g = {"slots": [], "groups": {"m": []}}
    assert not any(audit(g, [], [])["m"].values())
