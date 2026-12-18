import pytest
from cross_filtered_t2 import classify


@pytest.mark.parametrize("after", [1, 0])
def test_cross_preserves_both_switch_directions(after):
    before = 1 - after
    assert classify(before, after, before, before) == "joint"
    assert classify(before, after, before, after) == "motion"
    assert classify(before, after, after, before) == "delete"
    assert classify(before, after, after, after) == "either"
    with pytest.raises(ValueError):
        classify(after, after, before, before)
