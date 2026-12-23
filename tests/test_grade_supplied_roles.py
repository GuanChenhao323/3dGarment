import pytest
from audit_ordered_instructions import annotated

from experiments.structure import grade_supplied_roles as s


def test_three_error_stages():
    assert [s.status(i, False) for i in range(1, 5)] == [
        "wrong_kind",
        "wrong_side",
        "wrong_value",
        "pass",
    ]
    assert s.status(1, True) == "unknown"
    assert s.status(4, True) == "pass"
    assert [s.role_kind(i) for i in range(5)] == [
        "seam_equal",
        "ease",
        "ease",
        "gather",
        "gather",
    ]


def test_counts_with_unknown_contact():
    obj = {"a": 3, "b": 4}, [(("a", 0), ("b", 1), 0)]
    gold = annotated(obj, ops=[0])
    pred = {"ops": dict.fromkeys(s.src.ARMS, (0,)), "missing": [0]}
    allowed = s.domain(obj, {}, pred)
    z, c, levels = s.evaluate(obj, gold, [0], allowed)
    assert z["pass"] == z["missing"] == 1 and levels == [4]
    assert c["seam_equal"]["unsupported"] == 1
    pred["ops"]["shift"] = [["ease", 0, 0.1]]
    with pytest.raises(ValueError, match="Unsupported"):
        s.domain(obj, {}, pred)
    z, c, levels = s.evaluate(obj, gold, [["ease", 0, 0.1]], {0: {"ease"}})
    assert z["wrong_kind"] == 1 and c["seam_equal"]["ease"] == 1 and levels == [1]
