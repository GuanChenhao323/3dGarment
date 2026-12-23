import pytest

from experiments.structure import port_switch as s


def test_reciprocal_excess_and_duplicates():
    a = {"x": "a", "y": "b"}
    b = {"x": "b", "y": "a"}

    def cost(i, u, v):
        return 0 if [a, b][i][u] == v else (1.1 if i else 0.2)

    z = s.switch(a, b, cost, lambda p, q: 1.0)
    assert (
        z["replaced"] == 2
        and z["raw_excess_um"] == 400
        and z["post_per_um"] == 1100
        and not z["small"]
    )
    d = s.switch(a, b, lambda *_: 0, lambda *_: 0)
    assert d["target_duplicate"] and d["post_tie"] and d["raw_tie"]
    x = s.switch(a, {"x": "a", "z": "b"}, lambda *_: 0, lambda *_: 0)
    assert x["set_change"] and not x["target_duplicate"]
    with pytest.raises(ValueError, match="Nonoptimal"):
        s.switch(b, a, cost, lambda *_: 0)
