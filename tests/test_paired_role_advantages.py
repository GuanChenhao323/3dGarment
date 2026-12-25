import pytest

from experiments.structure import paired_role_advantages as study


def test_assignment_does_not_imply_two_predictions():
    def check(x, y):
        z = study.pair([0, 2], [1, 2], x, y)
        return [z[k] for k in study.STAGES]

    good = [0, 0, 1]
    a = [[2, 0, 0], good]
    assert check(a, [[1, 0, 0], good]) == [1, 0, 0, 0]
    assert check(a, [[0, 1, 2], good]) == [1, 1, 0, 0]
    assert check(a, [[0, 1, 0], [1, 0, 0]]) == [1, 1, 1, 0]
    assert check(a, [[0, 1, 0], good]) == [1, 1, 1, 1]
    assert study.pair([0], [1], [[1, 1, 0]], [[0, 1, 0]])["tie"] == 1
    with pytest.raises(ValueError, match="dispute"):
        study.pair([0], [0], [[1, 0, 0]], [[1, 0, 0]])


def test_break_ties_at_first_failure():
    assert study.bottleneck([0.75, 0.5, 0.25, 0]) == "assignment"
    assert study.bottleneck([0.9, 0.8, 0.7, 0.1]) == "complete"
    assert study.roles([], 2) == [0, 0] and study.roles(None, 2) is None
