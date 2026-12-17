import pytest
from exchange_programs import combine, donors
from transfer_typed_links import transfer


def test_whole_program_swaps_are_not_independent_seam_swaps():
    v = {"picks": [0], "actions": [1], "stitches": [1, 2]}
    r = [[0, 1], [1, 0], [0, 1]]
    other = [[1, 0], [0, 1], [1, 0]]
    p, d = donors([(3, v, r), (5, v, other)])
    assert len(p) == 2 and [p[j] for j in d[3]] == r and [p[j] for j in d[5]] == other
    with pytest.raises(ValueError):
        donors([(3, v, r), (5, {**v, "stitches": [2, 1]}, other)])
    with pytest.raises(ValueError):
        donors([(3, v, [[], [], []])])


def test_use_only_identical_predictions_from_the_recipient():
    def old(n):
        return {"rules": {"r": [n]}, "solutions": {"r": n}}

    result = transfer(
        {"status": "ok"},
        combine(old(1), old(2)),
        {"a": [2], "b": [1], "c": [3]},
        lambda d, r: {k: x[0] for k, x in r.items()},
    )
    assert result["solutions"] == {"a": 2, "b": 1, "c": 3}
    assert result["computed"] == 1
