import pytest
from draw_exact_witness import direct_stream
from witness_closure import counts, menus, supplied


def test_reversed_names_and_receiver_lengths_do_not_change_rule():
    target = {"z": 4, "a": 3}, [(("z", 1), ("a", 2), 1)]
    t = direct_stream(target)

    def decode(length):
        return supplied(
            t, target, {(("a", 2), ("z", 1)): ("gather", ("a", 2), 1.5, length)}
        )

    rules, m = decode(105.0)
    assert decode(190.0) == (rules, m)
    assert rules == [["gather", 1, 1.5]]
    assert sorted(m.values()) == sorted(
        (p, i) for p, n in target[0].items() for i in range(n)
    )


def test_interventions_separate_gathers_and_ease():
    a = ["ease", 0, 0.03]
    b = ["gather", 1, 1.6]
    arms = menus([0, 0, 0], [a, b, 0])
    assert arms["permuted"] == [b, 0, a]
    assert arms["declared"] == [a, b, 0]
    assert arms["gather"] == [0, b, 0]
    with pytest.raises(ValueError):
        menus([], [a])


def test_endpoint_bound_weaker_than_residual():
    a, b = ("a", 0), ("b", 0)
    m = {a: a, b: b}
    g = {"a": 3, "b": 3}, [(a, b, 0)]
    truth = {(a, b): ("gather", b, 2.0, 99.0)}
    assert counts(
        m, g, truth, {a: (80.0, 120.0), b: (150.0, 190.0)}, {a: 100.0, b: 170.0}
    ) == [0, 1]
    assert counts(
        m, g, truth, {a: (80.0, 120.0), b: (80.0, 120.0)}, {a: 100.0, b: 100.0}
    ) == [1, 1]
