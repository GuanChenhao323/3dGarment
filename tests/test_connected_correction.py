import pytest

from experiments.structure.connected_correction import apply, mask


def test_component():
    chosen, take = mask([{1}, {1, 2}, {2, 3}, {3}, {4}, set()], {0})
    assert chosen == {1, 2, 3}
    assert take == [True] * 4 + [False] * 2
    with pytest.raises(ValueError):
        mask([{1}], set())


def test_reuse():
    for cut in (0, 1):
        z = apply(None, None, None, {"cut": cut, "advice": cut}, None)
        assert z["extra"] == 0 and z["source"] == ("minimum" if cut else "projected")
    assert apply(None, None, {"invalid": "bad"}, None, None) is None
