from draw_permission_vote import choose

E = ["ease", 0, 0.05]
G = ["gather", 1, 1.30]


def test_whole_vector():
    v, rows = choose(
        [[1, 1, 0], [2, 0, 0], [1, 1, 1]], [G, E, E], [E, G, G], [[11, 6, 0], [0, 0, 7]]
    )
    assert (
        v["always"] == [E, G, G]
        and v["length"] == [E, E, G]
        and v["complement"] == [G, G, E]
    )
    assert rows[0]["indices"] == [0, 2] and rows[1]["before"] == 3


def test_no_equality_changes():
    v, rows = choose([[1, 1, 0], [1, 1, 1]], [G, 0], [E, E], [[99, 99], [0, 0]])
    assert not rows and all(x == [G, 0] for x in v.values())


def test_no_amount_only():
    v, rows = choose([[1, 1, 0]], [E], [["ease", 1, 0.06]], [[20], [0]])
    assert not rows and v["length"] == [E]
