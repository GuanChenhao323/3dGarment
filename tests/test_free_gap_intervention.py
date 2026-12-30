from experiments.structure import free_gap_intervention as g


def test_wrap_and_presence():
    f = g.FREE
    src = [f, 5, 9, f]
    target = {1: 1, 2: 1}
    for arm, result in (
        ("original", src),
        ("presence", [f, 5, f, 9, f]),
        ("count", [f, 5, 9]),
        ("both", [f, 5, f, 9]),
    ):
        assert g.edit(src, target, arm) == (result, 0, "mixed")


def test_minimum_and_decomposition():
    src = [5, g.FREE, 9]
    assert g.edit(src, {0: 0, 2: 1}, "both") == ([5, 9, g.FREE], 0, "presence")
    assert g.edit(src, {0: 0, 2: 0}, "presence") == (src, 1, "presence")
    assert g.effects(100, 80, 90, 40) == (35, 25)
