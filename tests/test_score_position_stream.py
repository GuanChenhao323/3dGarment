from score_position_stream import METRICS, reduce_paths


def test_ceiling_cannot_replace_selection():
    a = dict.fromkeys(METRICS, 0)
    b = dict.fromkeys(METRICS, 1)
    assert reduce_paths([a], [a, b], 0) == {"greedy": a, "mean": a, "any": b}
    assert reduce_paths([b], [], None) == {"greedy": b, "mean": a, "any": a}
