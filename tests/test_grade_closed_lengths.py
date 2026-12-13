import numpy as np
import pytest
from grade_closed_lengths import FIELDS, MEASURES, RAW, measure, over, unpack


def test_bidirectional():
    rules = [0, ["gather", 1, 1.5], ["gather", 0, 1.2]]
    sizes = np.array([[12.0, 15.0], [20, 30], [24, 20]])
    assert not over(sizes, rules)
    assert over(sizes[:, ::-1], rules) == {1, 2}
    assert over(sizes + np.array([[0, 1], [0, 0], [6, 0]]), rules) == {0, 2}
    with pytest.raises(ValueError):
        over(sizes, rules[:-1])


def test_rejected_pair():
    raw = dict.fromkeys(RAW, 0)
    post = dict.fromkeys(FIELDS, 0)
    post["generation_rejected"] = 1
    stats = unpack({"raw": raw, "independent": post, "equal": post}, 0)
    assert set(stats) == {"", "_eq"} and all(
        v["generation_rejected"] for v in stats.values()
    )
    assert measure({}, [], None, raw) == dict.fromkeys(MEASURES, 0)
