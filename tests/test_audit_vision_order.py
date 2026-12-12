import pytest
from audit_vision_order import NAMES, hits, keys, summarize


def test_gap_novelty():
    links = [(("a", 0), ("b", 0), 0)]
    a = keys(({"a": 3, "b": 3}, links))
    b = keys(({"a": 5, "b": 3}, links))
    c = keys(({"a": 3, "b": 3}, [(("a", 0), ("b", 0), 1)]))
    assert hits([a] * 8, b, list(range(8))) == [1, 1, 1, 0] * 2
    assert hits([a, c] + [a] * 6, c, list(range(8))) == [1, 0, 0, 0, 1, 1, 1, 1]
    rows, _ = summarize([a] * 8, [a, b], {m: [list(range(8))] * 2 for m in NAMES})
    assert all(
        r["available_oriented"] == r["n"] and r["available_exact"] == r["exact"]
        for r in rows
    )
    with pytest.raises(ValueError):
        hits([a] * 8, b, [1] * 8)
