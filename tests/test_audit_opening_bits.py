from audit_opening_bits import counts


def test_unmatched():
    a, b, c, d, e, f = ([f"p{i}", 0] for i in range(6))
    r = counts(
        [[a, b, 1], [c, d, 0], [e, f, 1]],
        [["gather", b, a, 1.2], ["seam_equal", d, c]],
        [["gather", 0, 1.4]] * 3,
    )
    assert r["tp"] == r["fp"] == r["unmatched_called"] == 1
    assert not r["donor"] and not r["fn"]
