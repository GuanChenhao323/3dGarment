from audit_ordered_amounts import level


def test_shared_ratio_interval():
    opt = (5, ["gather", 0, 1.4], 1.2, 1.8)
    a = (opt, ("gather", True, 1.25, 125))
    b = (opt, ("gather", True, 1.3, 130))
    c = (opt, ("gather", True, 1.6, 160))
    assert level([a, b]) == 6
    assert level([b, c]) == 5
    assert level([(opt, ("gather", True, 2.1, 210))]) == 4
    assert level([(opt, ("gather", True, 1.4, 140))]) == 7
    assert level([a, (opt, ("gather", False, 1.3, 130))]) == 2


def test_fixed_small_gather_and_ease_cap():
    a = ((3, ["gather", 0, 1.1], 1.1, 1.1), ("gather", True, 1.3, 130))
    b = ((1, ["ease", 0, 0.1], 1.02, 1.2), ("ease", True, 0.16, 116))
    assert level([a]) == 3
    assert level([b]) == 6
    assert level([a, b]) == 3
