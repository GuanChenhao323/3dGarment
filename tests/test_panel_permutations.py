import itertools
import math
import random

from experiments.structure.panel_permutations import bits, count_orders, domains


def test_exhaustive_panel_permutations():
    rng = random.Random(327)
    for groups in ("abbc", "aabbb", "aaabbcc", "aaaaaaa"):
        d = domains(groups)
        options = [
            p
            for p in itertools.permutations(range(len(d)))
            if all(d[i] & (1 << x) for i, x in enumerate(p))
        ]
        assert count_orders(d, []) == len(options)
        for _ in range(45):
            rules = []
            for _ in range(rng.randint(1, 7)):
                i, j = rng.choices(range(len(d)), k=2)
                pairs = {
                    (x, y) for x in bits(d[i]) for y in bits(d[j]) if rng.random() < 0.7
                }
                rules.append((i, j, pairs))
            truth = sum(
                all((p[i], p[j]) in allowed for i, j, allowed in rules) for p in options
            )
            assert count_orders(d, rules) == truth


def test_large_group_unassigned_and_same_panel():
    d = domains("a" * 15 + "bc")
    assert count_orders(d, []) == math.factorial(15)
    assert count_orders(d, [(2, 2, {(1, 1), (3, 4)})]) == math.factorial(14)
    assert count_orders(d, [(0, 1, {(1, 1)})]) == 0
    assert count_orders(
        d, [(0, 1, {(0, 1), (1, 0)}), (1, 0, {(1, 0)})]
    ) == math.factorial(13)
