import pytest
from grade_four_free import TEST, TOPO, best, endpoints


def test_mismatched_count_cannot_pass():
    wrong = dict.fromkeys(TOPO, 0)
    assert endpoints(wrong, None) == {**wrong, **dict.fromkeys(TEST, 0)}
    with pytest.raises(ValueError):
        endpoints({**wrong, "stitches": 1}, None)
    with pytest.raises(ValueError):
        endpoints(
            wrong,
            {**wrong, **dict.fromkeys(TEST, 1), "over": 0, "valid": 1, "t1_fail": 0},
        )


def test_reference_choice_is_per_metric():
    top = dict.fromkeys(TOPO, 1)
    z = {
        **top,
        **dict.fromkeys(TEST, 0),
        "valid": 1,
        "over": 0,
        "t1_fail": 0,
        "complete": 1,
        "verified": 1,
    }
    a = endpoints(top, z)
    b = endpoints(top, {**z, "full_rule": 1, "verified": 0, "over": 1})
    c = endpoints(top, {**z, "full_rule": 1, "verified": 0, "t1_fail": 1})
    assert a["cut"] and not b["length"] and c["length"] and not c["cut"]
    s = best([a, b, c])
    assert s["full_rule"] and s["verified"] and not s["joint"]
