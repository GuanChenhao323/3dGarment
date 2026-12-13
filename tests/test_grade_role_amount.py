from types import SimpleNamespace

import pytest
from draw_role_amount import exchange
from grade_role_amount import changes, strata


def test_minimum_ratio_is_a_separate_reference_stratum():
    g = SimpleNamespace(constraints=[])
    assert strata(g) == "none"
    g.constraints.append(SimpleNamespace(type="gather", args={"r": 1.1}))
    assert strata(g) == "modal"
    g.constraints.append(SimpleNamespace(type="gather", args={"r": 1.11}))
    assert strata(g) == "other"


def test_side_disagreement_does_not_count_as_amount_swap():
    a = ["gather", 0, 1.1]
    b = ["gather", 1, 1.4]
    c = ["gather", 1, 1.9]
    x = [0, a, 0, a, b, c]
    y = [a, 0, 0, b, b, b]
    rules = {
        "learned": x,
        "table": y,
        "hybrid": exchange(x, y),
        "reverse": exchange(y, x),
    }
    assert changes(rules) == dict.fromkeys(
        (
            "both_equal",
            "only_learned",
            "only_table",
            "opposite",
            "same_amount",
            "swapped",
        ),
        1,
    )
    rules["reverse"] = x
    with pytest.raises(ValueError):
        changes(rules)
