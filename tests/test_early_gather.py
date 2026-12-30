import pytest

from experiments.structure.early_gather_draw import cross, validate


def test_only_ratio_changes():
    a = [0, ["gather", 0, 1.2]]
    validate(a, [0, ["gather", 0, 1.3]])
    for v in (a, [0], [0, 0], [0, ["gather", 1, 1.3]], [0, ["ease", 0, 0.1]]):
        with pytest.raises(ValueError):
            validate(a, v)


def test_union_counts_a_single_design_once():
    sub = {k: {"fixed": int(k != "a")} for k in cross.ARMS}
    assert cross.options(sub, "a") == {
        "add_a": 0,
        "add_m": 1,
        "add_free": 1,
        "add_union": 1,
    }
    assert sum(cross.options(sub, "m").values()) == 0
