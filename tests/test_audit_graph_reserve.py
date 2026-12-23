import pytest

from experiments.structure import audit_graph_reserve as a


def test_nesting_attribution():
    assert a.change(0, 3, 1) == "gain"
    assert a.change(4, 1, 1) == "kept"
    assert a.change(4, 1, 2) == "loss"
    assert a.change(1, 1, 2) == "miss"
    with pytest.raises(ValueError, match="Invalid coverage"):
        a.state(dict(zip(["four_" + m for m in a.FIELDS], (1, 0, 1, 0), strict=True)))
    cases = [
        {
            "novel": i < 42,
            "scores": {"cyclic": 0 if i < 42 else 3, **dict.fromkeys(a.ARMS, 2)},
        }
        for i in range(500)
    ]
    data = {
        (v["subset"], v["stage"], v["event"]): v
        for v in a.tables(cases)["graph_reserve_changes.csv"]
        if v["method"] == "reserve"
    }
    assert data["all", "graph", "gain"]["gain"] == 42
    assert data["all", "exact", "kept"]["loss"] == 458
    assert data["novel", "direction", "miss"]["miss"] == 42
