import audit_protected_roles as a
import pytest


def test_truth_group_and_direction():
    t = ["gather", ("a", 1), ("b", 0), 1.6]
    p = ["gather", ("b", 0), ("a", 1), 1.3]
    assert a.role(t, p) == "reverse"
    plain = ["seam_equal", *t[1:3]]
    assert a.role(plain, p) == "false_gather" and a.role(t, plain) == "equal"
    r = {
        "labels": ["ordinary"],
        "bad": {"median_count": [0], "posterior": [], "equal_count": []},
    }
    v = a.summarize([a.stats([p], [plain], r)])
    assert v[0]["net"] == -1 and v[1]["net"] == 0
    with pytest.raises(ValueError):
        a.stats([plain], [plain], r)
