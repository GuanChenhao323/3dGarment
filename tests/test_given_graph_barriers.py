import pytest
from given_graph_barriers import counts


def test_original_errors_and_new_failures():
    v = counts(["gather", "seam_equal", "ease"], {0, 1}, {1, 2}, {2}, {1, 2}, 0, 1, 0)
    assert v["new_blocked"] == v["ease_new"] == v["harmed"] == v["fixed"] == 1
    assert v["free_lost"] == 1 and not v["coupled"]
    assert v["seam_equal_new"] == 0 and v["seam_equal_blocked"] == 1


def test_joint_failure_and_inclusion():
    assert counts(["ease"], set(), {0}, set(), set(), 0, 1, 1)["coupled"] == 1
    with pytest.raises(ValueError):
        counts(["ease"], set(), {0}, set(), {0}, 1, 1, 1)
