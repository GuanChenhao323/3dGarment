import numpy as np
from audit_matched_edits import Gallery, components, summary


def test_loop_and_shared_panel():
    e = ((0, 1, 0), (1, 1, 2), (2, 0, 1), (3, 1, 0))
    keys = [("a",), ("b", "a"), ("b", "b"), ("c",)]
    assert components(e, keys) == [e[:3], e[3:]]


def test_equal_context_weight_and_absent_control():
    x = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    gallery = Gallery(
        np.array([[1, 0], [1, 0], [0, 0], [1, 1], [0, 1], [0, 1], [1, 2]]), x
    )
    result = gallery.evaluate(((0, 1, 0),), np.eye(2))
    assert result["paired"] == [3, 3] and result["eligible"] == [4, 3]
    assert result["contexts"] == 2 and result["matched"][0] > 0 > result["matched"][1]
    full = gallery.evaluate(((0, 1, 0), (1, 2, 2)), np.eye(2))
    assert "pooled" not in full and "matched" not in full
    counts = summary(
        [[result], [result, full], [{"matched": [0, 1], "pooled": [0, 1]}]]
    )
    assert (
        counts["matched"] == 2 and counts["matched_gain"] == counts["matched_loss"] == 1
    )


def test_all_eligible_but_not_matched():
    gallery = Gallery(np.array([[1, 0], [0, 1]]), np.eye(2))
    z = gallery.evaluate(((0, 1, 0),), np.eye(2))
    assert z["contexts"] == 0 and z["pooled"] == [2.0, -2.0]
