import pytest

from experiments.structure import grade_cyclic_evidence as g


def test_decomposition_and_shift():
    scores = {
        "old": {"0": 2, "1": 1, "2": 5},
        "old_shift": {"0": 0, "1": 0, "2": 7},
        "cycle": {"0": 7, "1": 5, "2": 2},
        "cycle_shift": {"0": 4, "1": 2, "2": 9},
    }
    a = g.comparison({"a": 0, "b": 1}, {"a": 2}, scores)
    assert a["shared"] == -3 and a["exclusive"] == 1 and a["total"]["old"] == -2
    assert (
        a["info"]["only_shared"]
        == a["info"]["old_help"]
        == a["info"]["cycle_ahead"]
        == 1
    )
    with pytest.raises(ValueError):
        g.comparison({"a": 2}, {"a": 0, "b": 1}, scores)


def test_separate_decisions_require_real_gain():
    a = {k: {"first_exact": 187, "first_amount": 75} for k in g.ARMS}
    b = {k: {"support": 8, "first_exact": 1} for k in g.ARMS}
    assert g.gate(a, b) == {"select": 0, "allocate": 0}
    a["cycle"].update(first_exact=192, first_amount=80)
    assert g.gate(a, b) == {"select": 1, "allocate": 0}
    b["rebuild"]["support"] = 10
    a["cycle_shift"]["first_exact"] = 192
    assert g.gate(a, b) == {"select": 0, "allocate": 1}
