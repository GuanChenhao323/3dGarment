import pytest
from draw_gather_attribution import deduplicate, fixed


def test_reuse_compares_amount_and_direction():
    s = [["gather", 1, 1.4], 0]
    x = fixed(s)
    assert x == [["gather", 1, 1.1], 0]
    assert s[0][-1] == 1.4
    codes = {
        "separate": s,
        "equal": [0, 0],
        "fixed": x,
        "local": [["gather", 0, 1.1], 0],
    }
    assert all(k == v for k, v in deduplicate(codes).items())
    codes["local"] = fixed(s)
    assert deduplicate(codes)["local"] == "fixed"
    with pytest.raises(ValueError):
        fixed([["ease", 1, 0.08]])
