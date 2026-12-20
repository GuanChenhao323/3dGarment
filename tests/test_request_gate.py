from itertools import product

from check_request_gate import select


def test_gate_requires_clean_alternative_and_hard_exclusion():
    for a, b, r in product((0, 1), (0, 1), (None, 9.0, 10.0, 10.1)):
        p = {"a": {"ready": a, "built": 1, "radius": r}, "b": {"ready": b}}
        v = select("a", "b", p)
        assert v["a"] == "a"
        assert (v["ready_a"] == "b") == bool(not a and b)
        assert (v["hard_a"] == "b") == bool(not a and b and (r is None or r > 10))
        p["a"]["built"] = 0
        assert select("a", "b", p)["hard_a"] == "a"
