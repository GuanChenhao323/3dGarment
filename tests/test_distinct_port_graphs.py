import pytest

from experiments.structure import distinct_port_graphs as m


def example(label, n, score, flip=1):
    a, b = label + "a", label + "b"
    return {
        "integer": score,
        "plan": {
            "slots": {p: ["line"] * 6 for p in (a, b)},
            "stitches": [[[a, j], [b, j], flip] for j in range(n)],
        },
    }


def test_ignore_renaming_not_contour_loss():
    rows = [
        example("a", 1, 6),
        example("b", 1, 5),
        example("c", 1, 4, 0),
        example("d", 2, 3),
        example("e", 3, 2),
        example("f", 4, 1),
    ]
    first = {"plans": rows[:4], "stop": 0, "nodes": 3}
    v = m.extend(first, lambda n: (rows, 6, False))
    assert v["keep"] == [0, 3, 4, 5]
    assert v["stats"]["named_graphs"] == 2 and v["stats"]["named_contours"] == 3
    assert v["stats"]["lost_contours"] == 1 and v["stats"]["added_contours"] == 2
    assert v["stats"]["gap_nano"] == 2 and v["stats"]["used"] == 6
    with pytest.raises(ValueError, match="ranking"):
        m.extend(first, lambda n: (rows[::-1], 6, False))


def test_no_padding_on_interrupted_search():
    rows = [example(str(j), 1, 9 - j) for j in range(4)]
    v = m.extend({"plans": rows, "stop": 0, "nodes": 3}, lambda n: (rows, 5, True))
    assert v["keep"] == [0] and v["stats"]["incomplete"] and v["stats"]["node_limit"]
    assert v["stats"]["used"] == 4 and v["stats"]["nodes"] == 8
