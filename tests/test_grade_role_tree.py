import pytest

from experiments.structure import grade_role_tree as s


def test_supported_side_flip_and_kind():
    obj = {"a": 3, "b": 4}, [(("b", 0), ("a", 0), 0)]
    bank = {("a", "b", 1, 0): (0, {0: 0, 1: 0.1, 2: 0.2})}
    ops = {m: [["ease", 1, 0.1]] for m in s.src.ARMS}
    ops["tree"] = [["ease", 0, 0.2]]
    assert s.domain(obj, bank, ops) == {0: {"ease", "seam_equal"}}
    ops["tree"] = [0]
    with pytest.raises(ValueError, match="Kind drift"):
        s.domain(obj, bank, ops)
    ops["tree"] = [["ease", 1, 0.2]]
    with pytest.raises(ValueError, match="Unsupported"):
        s.domain(obj, bank, ops)


def test_two_independent_screens():
    full = {
        p: {m: {"kind": 50, "direction": 40, "amount": 30} for m in s.src.ARMS}
        for p in s.SETS
    }
    errors = {(m, k): {"ease": 2, "gather": 5} for m in s.src.ARMS for k in s.old.KINDS}
    full["flat"]["tree"].update(kind=55, amount=33)
    assert s.gate(full, full, errors) == {"draw": 1, "mechanism": 0}
    errors["tree", "ease"]["gather"] = 4
    full["star"]["tree"]["amount"] = 29
    assert s.gate(full, full, errors) == {"draw": 0, "mechanism": 1}
    errors["tree", "seam_equal"]["ease"] += 1
    assert not any(s.gate(full, full, errors).values())
