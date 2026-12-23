import pytest

from experiments.structure import predict_resize_guard as study
from tests.test_pinned_resize import example


def test_crossing_and_fallback():
    _, ops = example()
    z = study.variants(ops)
    assert z["roles"] == ops["emitted"] and z["numbers"] == ops["lookup"]
    assert z["plain"] == ops["equal"]
    ops["lookup"] = [(["ease", ["a", 0], ["b", 0], 0.2], 3.0)]
    z = study.variants(ops)
    assert z["numbers"] == ops["emitted"] and z["roles"] == ops["lookup"]
    ops["lookup"] = ops["ratio"]
    with pytest.raises(ValueError):
        study.variants(ops)


def test_swapped_donor_changes_role():
    assert study.role(["gather", ["a", 0], ["b", 0], 2]) != study.role(
        ["gather", ["b", 0], ["a", 0], 2]
    )
