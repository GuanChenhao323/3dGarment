import itertools
import math
import random

from experiments.structure.optimal_panel_cost import minimum, panel_cost, possible


def test_exact_tight_edges_certify_all_optima():
    rng = random.Random(124)
    for n in range(1, 7):
        for _ in range(12):
            a = [[rng.randrange(4) for _ in range(n)] for _ in range(n)]
            value, s = minimum(a)
            for p in itertools.permutations(range(n)):
                diff = sum(a[i][k] for i, k in enumerate(p)) - value
                assert diff >= 0
                assert diff == sum(s[i][k] for i, k in enumerate(p))
                assert (diff == 0) == all(s[i][k] == 0 for i, k in enumerate(p))


def test_sub_ulp_differences_and_ties():
    x = math.nextafter(1.0, 2.0)
    d, s, _ = panel_cost([[1.0, 1.0], [1.0, x]])
    assert d == 2**52
    assert s[0][1] + s[1][0] == 0 and s[0][0] + s[1][1] == 1
    _, tie, extra = panel_cost([[1.0, 1.0], [x, x]])
    assert tie == [[0, 0], [0, 0]] and extra == 0


def test_forbidden_component_pairs():
    assert possible([[None, 0], [None, 1]]) is None
    assert possible([[None, 0], [10**40, 1]]) == 10**40
    assert possible([[0, 1], [0, None]]) == 1
