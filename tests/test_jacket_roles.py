from jacket_edge_roles import classify, gaps


def test_subdividing_free_run_but_not_moving_seam():
    def graph(n, second):
        return (
            {"a": n, "b": 4},
            [(("a", 0), ("b", 1), 1), (("a", second), ("b", 3), 1)],
        )

    assert gaps(graph(5, 2)) == gaps(graph(9, 6))
    assert gaps(graph(5, 2)) != gaps(graph(9, 1))


def test_reference_partition():
    c = classify(
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        set(range(1, 8)),
        set(range(3, 8)),
        {frozenset((4, 3)), frozenset((7, 6))},
    )
    assert c == {
        "missing": 1,
        "unselected": 1,
        "wrong_pair": 1,
        "correct": 1,
        "all_mapped": 0,
        "all_selected": 0,
    }
