import pytest

from experiments.structure.count_displacement import profile, tables, transition


def test_same_degree_different_neighbors():
    sizes = {i: 4 for i in range(4)}

    def graph(edges):
        return sizes, [((i, 0), (j, 1), 0) for i, j in edges]

    a = profile(graph([(0, 1), (0, 1), (2, 3), (2, 3)]))
    b = profile(graph([(0, 1), (1, 2), (2, 3), (3, 0)]))
    c = profile(graph([(i, i) for i in range(4)]))
    assert a[0] == b[0] == c[0] == [2] * 4 and a != b and b != c
    assert c[1][0] == (2, 1, [])


def test_displaced_and_tied():
    good = [(7, 3), (7, 5)]
    assert transition(good, [(0, 1)], "width")["loss"] == "width"
    assert transition(good, [(0, 1), (5, 2)], "width")["loss"] == "strict"
    assert transition(good, [(4, 3.000001)], "width")["loss"] == "tie"
    with pytest.raises(ValueError, match="Cheaper"):
        transition(good, [(4, 3.01)], "width")
    with pytest.raises(ValueError, match="Duplicate"):
        transition(good, [(4, 1), (5, 2)], "width")


def test_transition_margins():
    rows = [
        {
            "original": transition([(0, 1)], [(7, 2)], "width"),
            "degree": transition([(7, 3)], [(5, 1)], "width"),
            "novel": i < 42,
            "unseen": i < 111,
            "miss": i < 159,
        }
        for i in range(500)
    ]
    out = tables(rows)["displacement_counts.csv"]
    a, b = out[:2]
    assert a["gain"] == a["gain_new_total"] == 500 and a["majority"] == 0
    assert b["loss"] == b["strict"] == 500 and b["majority"] == 1
