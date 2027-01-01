import numpy as np

from experiments.structure.reflection_decoder import (
    TAU,
    dec,
    formulate,
    optimize,
    resolved,
)


def example():
    keys = [(a,) for a in "abcd"] + [("a", "b"), ("c", "d")]
    vocab = (
        [[(), (1, 0, 0)]] * 2
        + [[(), (0, 0, 1)]] * 2
        + [[(), ((0, 0, 0),)], [(), ((2, 2, 1),), ((2, 2, 2),)]]
    )
    return dec.Search(keys, vocab), [("a", "d", 3), ("b", "c", 3)]


def test_pairwise_link_is_optional_and_changes_real_partner_flag():
    search, rules = example()
    for m in ("size", "mask", "joint"):
        p = formulate(search, rules, m)
        for cost in (0.5, 4.0):
            fine = np.array([20.0, 0.0] * 6 + [cost])
            ids, active, score = optimize(p, fine, 2, 10)
            if m == "joint" and cost > 2 * TAU:
                assert len(active) == 1 and np.isclose(score, 2 * TAU) and ids[-1] == 11
            else:
                assert active == [0, 1] and ids[-1] == 11 + int(m == "joint")
                assert score == (cost if m == "joint" else 0)


def test_mirror_mask_and_internal_self_stitch():
    sizes = {"a": 4, "b": 4}
    rules = [("a", "b", 4)]
    x = [(("a", 0), ("a", 1), 0)]
    y = x + [(("b", 2), ("b", 3), 1)]
    assert resolved(sizes, x, rules, [0], "size") == 0
    assert resolved(sizes, x, rules, [0], "mask") is None
    assert resolved(sizes, y, rules, [0], "mask") == 0
    assert resolved(sizes, y, rules, [0], "joint") is None
    assert resolved(sizes, y, rules, [], "joint") == 2
    assert resolved(sizes, [(("a", 0), ("b", 3), 1)], rules, [0], "joint") == 0
