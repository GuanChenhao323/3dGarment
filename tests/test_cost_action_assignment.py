import pytest
from cost_action_assignment import gap


def test_per_changed_panel():
    pairs = [("a", "B", 2.0), ("b", "A", 2.0), ("c", "C", 3.0)]
    ids = {"a": "A", "b": "B", "c": "C"}
    costs = {"a": 3.0, "b": 4.0, "c": 3.0}
    assert gap(pairs, ids, costs)["swap_gap_um"] == 1500
    with pytest.raises(ValueError):
        gap(pairs[:-1], ids, costs)
    with pytest.raises(ValueError):
        gap(pairs, ids, dict.fromkeys(ids, 0))
