from experiments.structure.rank_position import choose, predict, words
from experiments.structure.rank_transfer import ranks
from tests.test_rank_transfer import example


def test_roles_and_ties():
    x = words(ranks(example()), [0, ("gather", 1, 1.25)])
    assert x["a"] == ((("b", 0, 0), ("a", 2, 1), ("a", 1, 1)), (0, 3, 4))
    base = (5, (2,))
    a = (5, (0,))
    b = (7, (1,))
    c = (4, (3,))
    label = x["b"]
    mode = (label[0], (1,))
    wrong = ((("a", 1, 0),), (0,))
    rows = [(6, c, wrong), (7, b, mode), (8, a, label), (9, c, wrong)]
    result = predict(rows, rows[:1], base, label, mode)
    assert result == {
        "image": (c, 6),
        "partner": (b, 7),
        "role": (a, 8),
        "mode": (b, 7),
        "shift": (c, 6),
    }
    assert choose(rows, (8, (3,))) == ((8, (3,)), None)
    assert choose([(3, (6, (1,)), mode), *rows[1:3]], base) == ((6, (1,)), 3)
    assert set(predict([], [], base, label, mode).values()) == {(base, None)}
