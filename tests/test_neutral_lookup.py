import pytest

from experiments.structure.neutral_lookup import commands


def test_amount_only_and_declarations():
    x = ["gather", 1, 1.25]
    y = ["ease", 0, 0.08]
    rules, decl, owners = commands([x, 0], [0, 0], [y, y])
    assert rules["fixed"] == [["gather", 1, 1.1], 0]
    assert decl["fixed"] == [rules["fixed"][0], y]
    assert owners["local"] == "equal10"
    assert decl["local"] == [y, y] and decl["equal10"] == [0, 0]


def test_tied_and_misaligned():
    x = ["gather", 0, 1.1]
    _, _, owners = commands([x], [x], [0])
    assert owners["local"] == owners["fixed"] == "late"
    with pytest.raises(ValueError):
        commands([x], [], [0])
