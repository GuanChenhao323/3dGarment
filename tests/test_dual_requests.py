import pytest
from project_dual_requests import ALL, propose, requested


def test_equal_weight_and_skip():
    assert requested([1, 2], [3, 4], "dual") == [1, 2, 3, 4]
    assert requested([1, 2], [3, 4], "duplicate") == [1, 2, 1, 2]
    with pytest.raises(ValueError):
        requested([], [], "other")
    d = {"runs": {s: {"original": 0, "mode": 1} for s in ALL}}
    assert not any(propose(d, {s: [0, 1] for s in ALL}).values())
    for s in ALL:
        d["runs"][s]["mode"] = 0
    assert not any(propose(d, {s: [1, 1] for s in ALL}).values())
