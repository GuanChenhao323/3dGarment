import pytest
from grade_scaled_worst import join


def test_join_binds_case_and_draw():
    a = {"rank": 1, "unseen": 0, "direct": "a", "path": "b", "scaled": {}}
    b = {
        "rank": 1,
        "unseen": 0,
        "direct": "a",
        "input": "b",
        "scores": {},
        "population": "other",
    }
    assert join(a, b)["population"] == "other"
    for key in ("rank", "unseen", "direct", "path"):
        with pytest.raises(ValueError):
            join({**a, key: None}, b)
