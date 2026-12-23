import pytest

from experiments.structure import grade_deleted_gathers as g


def test_numerical_receiver_and_no_empty_success():
    assert not g.local([], [])["whole"]
    row = g.local(
        [["gather", 1, 1.25], ["gather", 0, 1.75]], [(0, 1.5, 18), (1, 1.5, 24)]
    )
    assert row == {"num": 2, "hit": 1, "present": 1, "whole": 0, "error": 7}


def test_fixed_role_does_not_allow_editing_ease():
    plan = {"stitches": [[["a", 1], ["b", 2], 0]], "operations": [["ease", 1, 0.2]]}
    k, _, rev = next(g.src.src.ordered(plan["stitches"]))
    c = g.src.model.image.role(plan["operations"][0], rev)
    values = {k: {c: [0.2, 0.1]}}
    with pytest.raises(ValueError, match="Unsupported edit"):
        g.check_list(plan, [["ease", 1, 0.1]], [0], values)
    plan["operations"] = [["gather", 1, 1.2]]
    values = {k: {c + 2: [1.1, 1.2]}}
    with pytest.raises(ValueError, match="Unsupported edit"):
        g.check_list(plan, [["gather", 1, 1.1]], [], values)
    g.check_list(plan, [["gather", 1, 1.1]], [0], values)


def test_threshold_and_control_ties():
    a = {**dict.fromkeys(g.src.ARMS, 7), "original": 4, "deleted": 9}
    assert g.gate(a, a)["advance"]
    for m in ("point", "frequency", "shift", "direct", "fitted"):
        assert not g.gate({**a, m: 9}, a)["advance"]
    assert g.gate({**a, "point": 9}, a)["point"] == 1
    assert not g.gate(a, {**a, "deleted": 3})["advance"]
    assert not g.gate({**a, "deleted": 8}, a)["advance"]
