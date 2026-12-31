from experiments.structure.rank_observed_vectors import select


def test_farthest_ties_and_complete_vectors():
    rows = [(0.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (0.6, 0.4)]
    small, all_rows = select(rows, [0.5, 0.5], 3)
    assert small == [(0.5, 0.5), (0.0, 1.0), (1.0, 0.0)]
    assert set(all_rows) == set(rows) and len(all_rows) == 4
    assert select(list(reversed(rows)), [0.5, 0.5], 3) == (small, all_rows)
    assert select([(0.0,)], [0.0]) == ([(0.0,)], [(0.0,)])
