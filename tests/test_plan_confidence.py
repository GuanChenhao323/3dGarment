import pytest

from experiments.structure.plan_confidence import match, share


def test_nonoverlapping_pairs():
    rows = [
        {"rank": i, "score": v, "size": [2, 3, int(i < 6)]}
        for i, v in enumerate([0.8, 0.5, 0.7, 0.7, 0.4, 0.9], 1)
    ]
    assert match(rows, "size") == {1: 5, 2: -4, 3: 0, 4: 2, 5: -1, 6: 0}
    assert 6 not in match(rows, "gather_size")
    assert match(rows, "unrestricted")[6] == 5
    assert match([{**r, "score": 0.5} for r in rows], "size") == dict.fromkeys(
        range(1, 7), 0
    )


def test_score_scale():
    assert share([1.0] * 4) == 0.25
    assert share([2000, 2001, 2010, 3000]) == pytest.approx(share([0, 1, 10, 1000]))
    with pytest.raises(ValueError):
        share([2, 0, 1, 2])
