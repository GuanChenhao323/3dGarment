import pytest

from experiments.structure import full_readout as s


def test_union_no_shift_and_no_impossible_hits():
    full = dict.fromkeys(s.test.LEVEL, 1)
    aligned = {"exact": 1, "direction": 1, "amount": 0}
    lists = {"flat4": aligned, "shift4x4": {**aligned, "amount": 1}}
    assert s.available(lists, full, full) == {"shape": 1, "direction": 1, "fixed": 0}
    with pytest.raises(ValueError, match="Missing generated"):
        missing = {**full, "fixed": 0}
        s.available(lists, missing, missing)
    with pytest.raises(ValueError, match="Restricted exceeds"):
        s.available(lists, full, {**full, "roles": 0})


def test_choice_boundaries():
    z = {"shape": 38, "fixed": 3, "both": 19, "direction": 19, "unknown": 0}
    assert s.decision(z) == "roles"
    assert s.decision({**z, "direction": 21}) == "values"
    assert s.decision({**z, "both": 18}) == "support"
    assert s.decision({**z, "fixed": 19}) == "ranking"
    assert s.decision({**z, "unknown": 1}) == "unknown"
