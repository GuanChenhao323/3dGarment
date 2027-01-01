import numpy as np

from experiments.structure.bundle_success import Book


def test_each_design_has_one_weight_even_with_repeated_occurrences():
    a, b = np.log(1.2), np.log(1.5)
    table = Book((5,), [(0, (a,), (100.0,))] * 5 + [(1, (b,), (100.0,))], [(float(a),)])
    q, w = table.winners(np.array([0.2, 0.9]))
    assert q == 2 / 3 and table.logs[w].tolist() == [[b]]
    q, w = table.winners(np.array([0.9, 0.2]))
    assert np.isclose(q, 2 / 3) and table.logs[w].tolist() == [[a]]


def test_whole_vector_and_median_tie_break():
    a, b = np.log(1.2), np.log(1.5)
    rows = [(0, (a, b), (120, 120)), (0, (b, a), (120, 120))]
    table = Book((5, 5), rows, [(a, a)])
    w = table.winners(np.ones(1))
    assert table.resolve([a, b], w) == (0.5, [a, b])
    assert table.resolve([b, a], w) == (0.5, [b, a])
    assert table.resolve([a, a], w) == (0.5, [a, b])


def test_constant_commands_and_stable_truncation():
    table = Book((0,), [(0, (0.0,), (0.0,))], [(0.0,)])
    assert table.resolve([0], table.winners(np.zeros(1))) == (1.0, [0.0])
    a, b = np.log(1.2), np.log(1.5)
    table = Book(
        (5,), [(i, (a if i < 32 else b,), (300.0,)) for i in range(68)], [(b,)]
    )
    assert table.resolve([b], table.winners(np.zeros(68))) == (1.0, [a])
