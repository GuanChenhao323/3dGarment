import pytest

pytest.importorskip("torch")
from score_stitch_vertex import KEYS, compare, grade


def test_rejection_is_retained_without_credit():
    z, trace, _ = grade({"status": "generation_rejected"}, None, None, None)
    assert z == dict.fromkeys(KEYS, 0) and trace is None
    with pytest.raises(ValueError):
        grade({"status": "broken"}, None, None, None)


def test_fixed_rule_addresses_and_threshold():
    class Edge:
        def __init__(self, d):
            self.d = d

        def length(self):
            return self.d

    class Pattern:
        def edge(self, k):
            return Edge({"a": 100, "b": 103, "c": 103.1}[k[0]])

    ops = [["seam_equal", ["a", 0], [x, 0]] for x in ("b", "c")]
    assert compare(Pattern(), ops) == {1}
