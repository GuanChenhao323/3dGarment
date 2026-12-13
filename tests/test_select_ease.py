import pytest
from select_ease import POLICIES, transform


def test_independent_factors():
    codes = [0, ["gather", 0, 1.2], ["ease", 1, 0.04], ["ease", 0, 0.1]]
    score = [0.6, 0.3, 0.89999, 0.9]
    a, b, c = [transform(codes, score, *v) for v in POLICIES.values()]
    assert a == [*codes[:2], 0, ["ease", 0, 0.1]]
    assert b == [*codes[:2], ["ease", 1, 0.02], ["ease", 0, 0.05]]
    assert c == [*codes[:2], 0, ["ease", 0, 0.05]]
    assert codes[-2:] == [["ease", 1, 0.04], ["ease", 0, 0.1]]
    with pytest.raises(ValueError):
        transform(codes, score[:-1], True, 1)
    with pytest.raises(ValueError):
        transform(codes, [0.6, 0.3, 0.1, float("nan")], True, 1)
