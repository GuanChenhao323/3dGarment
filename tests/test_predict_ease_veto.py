import pytest

from experiments.structure.predict_ease_veto import commands, select


def test_same_count_different_positions():
    a = ["gather", 0, 1.3]
    b = ["gather", 1, 1.1]
    e = ["ease", 1, 0.06]
    base = [a, b, 0, b]
    other = [e, 0, e, b]
    probs = [[0.1, 0.8, 0.1], [0.2, 0.3, 0.5], [0.9, 0.1, 0], [0.2, 0.1, 0.7]]
    take = select(4, base, probs, other)
    assert take["ease"] == [0] and take["weak"] == [1]
    assert take == select(4, base, probs, other)
    assert len(take["random"]) == 1 and take["random"][0] != 2
    r = {"base": base, "interval": other, "remove": take}
    assert commands(r, "ease") == ([0, b, 0, b], [e, b, e, b])
    assert commands(r, "keep") == (base, [a, b, e, b])


def test_empty_and_mismatched():
    assert not any(select(1, [], [], []).values())
    with pytest.raises(ValueError):
        select(3, [0], [], [0])
