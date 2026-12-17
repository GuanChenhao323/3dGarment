import pytest
from cross_generator_coverage import (
    FLAGS,
    KEYS,
    STRUCTURE,
    decision,
    metrics,
    partition,
    union,
)


def test_never_mix_different_drafts():
    a = metrics(dict.fromkeys(FLAGS, 1), dict.fromkeys(KEYS, 0))
    b = metrics(dict.fromkeys(FLAGS, 0), dict.fromkeys(KEYS, 1))
    c = union([a, b])
    assert c["exact"] == c["joint"] == 1
    assert c["exact_joint"] == c["incidence_joint"] == 0


def test_disjoint_partition():
    z = dict.fromkeys(FLAGS, 1)
    t = {"miss_" + k: 0 for k in STRUCTURE}
    assert partition(z, t) == "exact"
    z["exact"] = 0
    assert partition(z, t) == "free"
    z["oriented"] = 0
    assert partition(z, t) == "order"
    z["incidence"] = 0
    with pytest.raises(ValueError):
        partition(z, t)
    t["miss_stitches"] = 1
    assert partition(z, t) == "stitches"


def test_decide_from_additional_cases():
    assert decision(10, 15) == "execution"
    assert decision(9, 10) == "redraw"
    assert decision(3, 9) == "generation"
