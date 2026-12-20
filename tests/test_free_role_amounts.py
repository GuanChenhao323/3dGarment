from exchange_free_role_amounts import exchange


def test_only_identical_direction_and_kind():
    a = [
        0,
        ["ease", 0, 0.04],
        ["ease", 1, 0.07],
        ["gather", 0, 1.2],
        ["gather", 1, 1.3],
    ]
    b = [
        ["ease", 1, 0.04],
        ["ease", 1, 0.08],
        ["gather", 1, 1.2],
        ["gather", 0, 1.5],
        0,
    ]
    x = exchange(a, b)
    y = exchange(b, a)
    assert x == a[:3] + [b[3], a[4]]
    assert exchange(x, y) == a
    assert exchange(y, x) == b
