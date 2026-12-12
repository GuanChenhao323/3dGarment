import pytest
from solve_gather_gate import gate, selected


def test_gate_at_tie_and_nearby_ratios():
    v = [1.1, 1.2, 1.4]
    w = [0.25, 0.5, 0.25]
    assert not gate(0.5, 0, v, w, 1)["majority"]
    t = gate(0.6, 100, v, w, 1)
    assert t["majority"] and not t["coverage"] and t["mass"] == 0.5
    assert gate(0.6, 15, v, w, 1)["coverage"]
    assert gate(0.9, 100, v, w, 1)["coverage"]
    for bad in (float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError):
            gate(bad, 100, v, w, 1)
    with pytest.raises(ValueError):
        gate(0.6, 100, v, w, 0)
    with pytest.raises(ValueError):
        selected({}, [], [], v, [1])
