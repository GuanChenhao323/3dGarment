from itertools import permutations
from types import SimpleNamespace

import pytest
from audit_contour_orbits import alignments, bound, programs


def test_component_assignment_is_joint():
    costs = {(0, 0): [0, 2], (0, 1): [2, 4], (1, 0): [1, 6], (1, 1): [5, 7]}
    assert bound(2, costs) == 3
    assert bound(2, costs, True) == 10
    with pytest.raises(ValueError):
        bound(2, {(0, 1): [0], (1, 1): [0]})


def test_swap_donors_changes_label_even_on_same_seam():
    g = ({"a": 3, "b": 3}, [(("a", 0), ("b", 0), 1)])
    truth = SimpleNamespace(
        seam_relation_for_stitch=lambda a, b: SimpleNamespace(
            type="gather", args={"a": ("a", 0), "b": ("b", 0), "r": 1.25}
        )
    )
    n, z, a, r = programs(g, g, truth)
    assert n == 1 and len(z[0, 0]) == 2
    assert len(next(iter(a.values()))) == 1 and len(next(iter(r.values()))) == 2


def test_complete_root_list_matches_brute_force():
    g = ({"a": 3, "b": 3}, [(("a", i), ("b", i), 0) for i in range(3)])
    n, m = alignments(g, g)
    assert n == 1
    vs = [(p, i) for p in "ab" for i in range(3)]

    def succ(x):
        return x[0], (x[1] + 1) % 3

    def mate(x):
        return ("a" if x[0] == "b" else "b"), x[1]

    def valid(t):
        f = dict(zip(vs, t, strict=True))
        return all(f[op(v)] == op(f[v]) for v in vs for op in (succ, mate))

    assert {tuple(w[v] for v in vs) for w in m[0, 0]} == {
        t for t in permutations(vs) if valid(t)
    }
