from audit_anonymous_prefix import diagnose, rings, support


def test_sorted_prefix():
    vocab = [bytes([4, 5, 7, 9]), bytes([4, 6, 8]), bytes([6, 9])]
    assert [
        support(vocab, x) for x in ([2], [4, 5, 8], [4, 6], [4, 6, 8, 9], [7], [6, 9])
    ] == [0, 2, 2, 3, 0, 2]


def test_first_mismatch():
    t = [4, 5, 6, 9]
    assert diagnose(t, t, 4)["same"]
    assert diagnose(t, [4, 7, 6, 9], 2)["early"]
    assert diagnose(t, [4, 7, 6, 9], 1)["side"]
    assert diagnose(t, [4, 6, 6, 9], 1)["at"]
    assert not diagnose(t, [4, 6, 6, 9], 1)["side"]
    assert diagnose(t, [4, 5, 6, 10], 1)["late"]


def test_ring_identity():
    def key(second, k=0, f=0):
        return next(
            rings(
                {"p": 5, "a": 4, "b": 4},
                [(("p", k), ("a", 0), 0), (("p", (k + 2) % 5), (second, 1), f)],
            )
        )

    assert key("a") == key("a", 4)
    assert key("a") != key("b")
    assert key("a") != key("a", 0, 1)
