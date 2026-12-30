import pytest

from experiments.structure.boundary_command_support import errors


def test_count_and_support_are_distinct():
    x = ["gather", "ease", "seam_equal"]
    assert errors([1, 2, 3], x, x[::-1]) == {
        "menu": "choice",
        "count": "assignment",
        "dg": 0,
        "de": 0,
    }
    assert errors([1, 1, 2], x, ["ease"] * 3) == {
        "menu": "recombine",
        "count": "both",
        "dg": 1,
        "de": -2,
    }
    assert errors([1, 1, 1], x, ["ease", "ease", "gather"])["menu"] == "unsupported"
    assert not errors([2, 3, 4], x, x)
    with pytest.raises(ValueError):
        errors([2, 2, 2], x, ["ease"] * 3)
    with pytest.raises(ValueError):
        errors([1, 3, 2], x, x)
