from itertools import combinations_with_replacement, permutations

from experiments.structure.boundary_capacity import deficit, inspect


def test_exact_shortcut():
    for c in combinations_with_replacement(range(3, 7), 4):
        for d in combinations_with_replacement(range(8), 4):
            assert deficit(c, d) == min(
                sum(max(x - y, 0) for x, y in zip(p, c, strict=True))
                for p in permutations(d)
            )


def test_global_surplus_cannot_move_to_another_panel():
    r = inspect([([3, 7], 2), ([4, 4, 4], 3)], [5, 5], [5, 6])
    assert r["total"] == 1 and not r["per_panel"] and r["extra"] == 2
    assert not r["exact_sizes"] and not r["add_bound"]


def test_addition_and_shape_require_same_proposal():
    r = inspect([([5, 5], 5), ([3, 7], 2)], [5, 5], [5, 6])
    assert r["per_panel"] and not r["exact_sizes"] and not r["add_bound"]
    r = inspect([([6, 5], 4)], [5, 5], [5, 6])
    assert r["exact_sizes"] and r["add_bound"]
    r = inspect([([7], 3)], [5, 5], [5, 6])
    assert not any(r.values())
